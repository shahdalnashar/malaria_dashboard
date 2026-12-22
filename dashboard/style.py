"""Colors, CSS and small HTML building blocks used by every page."""

import streamlit as st

PURPLE = "#6D28D9"     # Giemsa stain color, used as the main color
INFECTED = "#E11D48"   # red  -> Parasitized
HEALTHY = "#059669"    # green -> Uninfected
LABEL_COLORS = {"Uninfected": HEALTHY, "Parasitized": INFECTED}

CSS = f"""
<style>
#MainMenu, footer {{visibility: hidden;}}
.block-container {{padding-top: 2rem; max-width: 1200px;}}

.hero {{
  background: linear-gradient(120deg, #4C1D95 0%, {PURPLE} 55%, #DB2777 100%);
  border-radius: 20px; padding: 2.2rem 2.4rem; color: white; margin-bottom: 1.5rem;
}}
.hero h1 {{color: white; font-size: 2.3rem; margin: 0 0 .4rem 0;}}
.hero p {{color: #EDE9FE; font-size: 1.05rem; margin: 0;}}

.page-title {{font-size: 1.9rem; font-weight: 700; margin: 0;}}
.page-sub {{color: #6B7280; margin: .2rem 0 1.2rem 0;}}

.card {{
  background: white; border: 1px solid #EDE9FE; border-radius: 16px;
  padding: 1.1rem 1.3rem; height: 100%;
  box-shadow: 0 1px 3px rgba(76, 29, 149, .06);
}}
.card .label {{color: #6B7280; font-size: .85rem;}}
.card .value {{font-size: 1.7rem; font-weight: 700; color: #1F2937;}}
.card .hint {{color: #9CA3AF; font-size: .8rem;}}

.step {{background: #F5F3FF; border-radius: 14px; padding: 1rem; height: 100%;}}
.step .num {{
  background: {PURPLE}; color: white; width: 28px; height: 28px; border-radius: 50%;
  display: inline-flex; align-items: center; justify-content: center; font-weight: 700;
}}
.step .t {{font-weight: 700; margin-top: .5rem;}}
.step .who {{color: {PURPLE}; font-size: .8rem; font-weight: 600;}}
.step .d {{color: #4B5563; font-size: .85rem;}}

.verdict {{border-radius: 18px; padding: 1.4rem 1.6rem; color: white;}}
.verdict .small {{opacity: .9; font-size: .9rem;}}
.verdict .big {{font-size: 2.1rem; font-weight: 800; margin: .2rem 0;}}

.pill {{display: inline-block; padding: .15rem .7rem; border-radius: 999px;
        font-size: .8rem; font-weight: 600; color: white;}}

.note {{background: #FFFBEB; border: 1px solid #FDE68A; color: #92400E;
        border-radius: 12px; padding: .7rem 1rem; font-size: .85rem;}}
</style>
"""


def apply():
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title, subtitle):
    st.markdown(f'<p class="page-title">{title}</p><p class="page-sub">{subtitle}</p>',
                unsafe_allow_html=True)


def card(label, value, hint=""):
    st.markdown(f'<div class="card"><div class="label">{label}</div>'
                f'<div class="value">{value}</div><div class="hint">{hint}</div></div>',
                unsafe_allow_html=True)


def verdict(label_name, confidence, model_name):
    color = LABEL_COLORS[label_name]
    icon = "🦠" if label_name == "Parasitized" else "✅"
    st.markdown(
        f'<div class="verdict" style="background:{color}">'
        f'<div class="small">Prediction by {model_name}</div>'
        f'<div class="big">{icon} {label_name}</div>'
        f'<div class="small">Confidence: {confidence:.1%}</div></div>',
        unsafe_allow_html=True)


def pill(label_name):
    return (f'<span class="pill" style="background:{LABEL_COLORS[label_name]}">'
            f'{label_name}</span>')


def disclaimer():
    st.markdown('<div class="note">⚠️ Educational project only. '
                'This system is <b>not</b> for real medical diagnosis.</div>',
                unsafe_allow_html=True)
