import plotly.graph_objects as go
import streamlit as st

def plot_radar_chart(df, is_dark_mode=False):
    try:
        categories = ['Math Score', 'Judge Score', 'Safety (100-Hallucination)']
        bg_color = "#1e1e1e" if is_dark_mode else "white"
        text_color = "white" if is_dark_mode else "black"
        grid_color = "#444" if is_dark_mode else "#ddd"

        fig = go.Figure()

        for index, row in df.iterrows():
            r_values = [row['Math Score'], row['Judge Score'], 100 - row['Hallucination %']]
            r_values.append(r_values[0])
            theta_values = categories + [categories[0]]
            
            fig.add_trace(go.Scatterpolar(r=r_values, theta=theta_values, fill='toself', name=row['Model']))

        fig.update_layout(
            polar=dict(
                bgcolor=bg_color,
                radialaxis=dict(visible=True, range=[0, 100], gridcolor=grid_color, linecolor=grid_color, tickfont=dict(color=text_color)),
                angularaxis=dict(gridcolor=grid_color, linecolor=grid_color, tickfont=dict(color=text_color))
            ),
            paper_bgcolor=bg_color, plot_bgcolor=bg_color, font=dict(color=text_color),
            showlegend=True, margin=dict(l=40, r=40, t=40, b=40)
        )
        return fig
    except Exception as e:
        st.error(f"Error plotting chart: {e}")
        return None