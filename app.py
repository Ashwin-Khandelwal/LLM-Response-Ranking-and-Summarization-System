import streamlit as st
import shutil
import ollama
import pandas as pd
import psutil
from datetime import datetime
import plotly.graph_objects as go

# Local Imports
from config import get_session_id, VECTOR_DB_OPTIONS
from hardware.analyzer import HardwareAnalyzer, check_system_health, get_ollama_models
from processing.documents import save_uploaded_files
from processing.chunking import process_files_to_chunks
from utils.validation import validate_file_size
from utils.visualization import plot_radar_chart
from storage.vector_store_factory import VectorStoreFactory
from evaluators.semantic import SemanticEvaluator
from evaluators.judge import LLMJudgeEvaluator

# ==========================================
# 1. SETUP & SESSION
# ==========================================
st.set_page_config(page_title="LLM Reranker & Judge", page_icon="⚖️", layout="wide")

if "processing_complete" not in st.session_state: st.session_state.processing_complete = False
if "responses" not in st.session_state: st.session_state.responses = {}
if "eval_results" not in st.session_state: st.session_state.eval_results = None
if "session_id" not in st.session_state: st.session_state.session_id = get_session_id()
if "selected_vector_db" not in st.session_state: st.session_state.selected_vector_db = "Qdrant"

def cleanup_data():
    if 'chunks' in st.session_state: del st.session_state.chunks
    st.session_state.responses = {}
    try:
        store = VectorStoreFactory.create_store(
            st.session_state.selected_vector_db,
            **VECTOR_DB_OPTIONS[st.session_state.selected_vector_db]
        )
        store.cleanup(st.session_state.session_id)
    except Exception:
        pass

def check_vector_db_health(db_type):
    """Check health of selected vector database"""
    try:
        return VectorStoreFactory.check_store_health(
            db_type, 
            **VECTOR_DB_OPTIONS[db_type]
        )
    except Exception:
        return False

# ==========================================
# 2. SIDEBAR
# ==========================================
hw_analyzer = HardwareAnalyzer()

with st.sidebar:
    st.header("⚙️ Configuration")
    dark_mode = st.checkbox("🌙 Enable Dark Mode", value=False)
    
    # CSS injection for Dark Mode
    if dark_mode:
        st.markdown("""<style>.stApp { background-color: #0e1117; color: #fafafa; }</style>""", unsafe_allow_html=True)

    st.subheader("🔌 System Status")
    health = check_system_health()
    
    col1, col2 = st.columns(2)
    with col1:
        if health["ollama"]: st.success("✓ Ollama")
        else: st.error("✗ Ollama")
    with col2:
        if health["qdrant"]: st.success("✓ Qdrant")
        else: st.error("✗ Qdrant")
    
    st.divider()
    
    # Vector Database Selection with inline status
    st.subheader("💾 Vector Database")
    available_dbs = VectorStoreFactory.get_available_stores()
    
    # Check health for all DBs
    db_health_status = {}
    for db in available_dbs:
        db_health_status[db] = check_vector_db_health(db)
    
    # Create options with status indicators
    db_options = []
    for db in available_dbs:
        status = "✓" if db_health_status[db] else "✗"
        db_options.append(f"{status} {db}")
    
    selected_db_display = st.selectbox(
        "Select Vector Database",
        db_options,
        index=available_dbs.index(st.session_state.selected_vector_db),
        help="✓ = Available | ✗ = Unavailable"
    )
    
    # Extract actual DB name from display string
    selected_db = selected_db_display.split(" ", 1)[1]
    
    # Update selected DB if changed
    if selected_db != st.session_state.selected_vector_db:
        st.session_state.selected_vector_db = selected_db
        st.rerun()
    
    vector_db_health = db_health_status[st.session_state.selected_vector_db]
    
    # Show DB-specific info
    db_config = VECTOR_DB_OPTIONS[st.session_state.selected_vector_db]
    with st.expander(f"ℹ️ {st.session_state.selected_vector_db} Configuration"):
        if db_config.get('requires_server'):
            st.info(f"**Type**: Server-based\n\n**Connection**: {db_config.get('host', 'N/A')}:{db_config.get('port', 'N/A')}")
        else:
            st.info(f"**Type**: Local storage\n\n**Path**: {db_config.get('persist_directory') or db_config.get('index_path', 'N/A')}")
        
        if not vector_db_health:
            st.warning("⚠️ This database is currently unavailable. Please check installation and configuration.")

    # Compatibility Modal
    @st.dialog("📊 Model Compatibility Report")
    def show_compatibility_modal(models_list, analyzer):
        for model in models_list:
            analysis = analyzer.analyze_model(model)
            st.write(f"**{model}** - {analysis['label']}")
            st.progress(analysis['score'] / 100)
            st.divider()

    if health["ollama"] and st.button("📊 Check Model Compatibility"):
        show_compatibility_modal(get_ollama_models(), hw_analyzer)
            
    st.divider()
    models_list = get_ollama_models()
    
    if models_list:
        embed_model = st.selectbox("Embedding Model", models_list, index=0)
        judge_model = st.selectbox("Judge Model (Tier 2)", models_list, index=0)
        gen_models = st.multiselect("Generation Models", models_list)
    else:
        st.warning("No models found.")
        gen_models = []
    
    st.markdown("---")
    uploaded_files = st.file_uploader("Upload Context", type=['pdf', 'txt', 'xlsx','docx','csv'], accept_multiple_files=True)
    
    with st.expander("🔧 Advanced Settings"):
        chunk_size = st.number_input("Chunk Size", value=1500, step=100)
        chunk_overlap = st.number_input("Chunk Overlap", value=250, step=50)
        top_k = st.slider("Retrieval Limit", 5, 30, 15)
        temp = st.slider("Temperature", 0.0, 1.0, 0.7)
        weight_math = st.slider("Math Weight", 0.0, 1.0, 0.4)
        weight_judge = st.slider("Judge Weight", 0.0, 1.0, 0.6)

    if st.button("🔄 Reset System"):
        cleanup_data()
        st.session_state.clear()
        st.rerun()

# ==========================================
# 3. MAIN UI
# ==========================================
st.title("⚖️ LLM Response Ranking System")
st.caption(f"Using **{st.session_state.selected_vector_db}** for vector storage")

user_query = st.text_area("Enter your prompt:", height=100, placeholder="What insights...?")

# Check if system is ready
system_ready = health["ollama"] and vector_db_health

if st.button("🚀 Run Analysis", type="primary", disabled=not system_ready):
    if not uploaded_files or not user_query or not gen_models:
        st.warning("Inputs missing.")
    else:
        cleanup_data()
        with st.status("Processing...", expanded=True) as status:
            try:
                paths, temp_dir = save_uploaded_files(uploaded_files)
                chunks = process_files_to_chunks(paths, chunk_size, chunk_overlap)
                st.session_state.chunks = chunks
                shutil.rmtree(temp_dir)
                
                # Setup Vector Store using factory
                st.write(f"📦 Initializing {st.session_state.selected_vector_db}...")
                store = VectorStoreFactory.create_store(
                    st.session_state.selected_vector_db,
                    **VECTOR_DB_OPTIONS[st.session_state.selected_vector_db]
                )
                
                collection_name = f"collection_{st.session_state.session_id}"
                dummy = ollama.embeddings(model=embed_model, prompt="test")['embedding']
                store.setup_collection(collection_name, len(dummy))
                store.index_documents(collection_name, chunks, embed_model)
                
                # Retrieval
                st.write("🔍 Retrieving context...")
                context_chunks = store.retrieve_context(collection_name, user_query, embed_model, top_k)
                st.session_state.context_chunks = context_chunks
                
                # Generation
                context_text = "\n\n---\n\n".join(context_chunks)
                enhanced_prompt = f"Context:\n{context_text}\n\nQuestion:\n{user_query}"
                
                responses = {}
                for model in sorted(gen_models):
                    st.write(f"🤖 Generating with {model}...")
                    try:
                        resp = ollama.generate(model=model, prompt=enhanced_prompt, options={'temperature': temp})
                        responses[model] = resp['response']
                    except Exception as e:
                        responses[model] = f"Error: {str(e)}"
                
                st.session_state.responses = responses
                st.session_state.user_query = user_query
                st.session_state.processing_complete = True
                status.update(label="Complete!", state="complete", expanded=False)
            except Exception as e:
                st.error(f"Error: {e}")
                status.update(label="Failed", state="error")

# ==========================================
# 4. EVALUATION & RESULTS
# ==========================================
if st.session_state.processing_complete:
    st.divider()
    if st.button("⚡ Run Evaluation"):
        with st.spinner("Grading..."):
            # Semantic
            sem_eval = SemanticEvaluator(embed_model)
            df_sem = sem_eval.evaluate(st.session_state.user_query, st.session_state.responses, st.session_state.chunks)
            
            # Judge
            judge = LLMJudgeEvaluator(judge_model, embed_model)
            judge_results = []
            progress = st.progress(0)
            sorted_models = sorted(st.session_state.responses.keys())
            
            for i, model in enumerate(sorted_models):
                scores = judge.evaluate(st.session_state.user_query, st.session_state.context_chunks, st.session_state.responses[model])
                judge_results.append({
                    "Model": model, "Judge Score": scores['accuracy_score'],
                    "Hallucination %": scores['hallucination_score'], "Coherence": scores['coherence_score'],
                    "Explanation": scores['explanation']
                })
                progress.progress((i+1)/len(sorted_models))
            
            df_judge = pd.DataFrame(judge_results)
            st.session_state.eval_results = pd.merge(df_sem, df_judge, on="Model")
            st.success("Evaluation Complete")

    if st.session_state.eval_results is not None:
        df = st.session_state.eval_results.copy()
        df["Final Score"] = (df["Math Score"] * weight_math) + (df["Judge Score"] * weight_judge)
        df = df.sort_values("Final Score", ascending=False)
        
        c1, c2 = st.columns([1,1])
        with c1: st.dataframe(df, use_container_width=True, hide_index=True)
        with c2: 
            fig = plot_radar_chart(df, dark_mode)
            if fig: st.plotly_chart(fig, use_container_width=True)

        # Tabs for responses
        tabs = st.tabs(df["Model"].tolist())
        for i, (_, row) in enumerate(df.iterrows()):
            with tabs[i]:
                st.write(st.session_state.responses[row["Model"]])
                with st.expander("Evaluation Details"):
                    st.write(row["Explanation"])

    # Footer
    st.caption(f"Session: {st.session_state.session_id} | Vector DB: {st.session_state.selected_vector_db} | Memory: {psutil.Process().memory_info().rss / 1024**2:.1f} MB")