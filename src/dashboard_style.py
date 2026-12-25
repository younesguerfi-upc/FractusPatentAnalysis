"""Local, static artwork and presentation for the Streamlit dashboard."""
from pathlib import Path

import streamlit as st


def apply_dashboard_style():
    st.html(Path(__file__).with_name("dashboard.css"))


def masthead():
    """Draw a radio wave using local vector paths. No third-party assets."""
    curves = "".join(
        f'<path d="M0 {110+i*2} C160 {110+i*2} 186 {10+i*7} 320 100 '
        f'S485 {220-i*10} 660 {22+i*6}" opacity="{0.34+i*.025:.2f}"/>'
        for i in range(19)
    )
    st.html(f"""
    <header class="fr-hero">
      <svg viewBox="0 0 640 200" preserveAspectRatio="none" aria-hidden="true">
        <defs>
          <linearGradient id="fr-wave">
            <stop stop-color="#32efe3" stop-opacity="0"/>
            <stop offset=".45" stop-color="#35e4dc"/>
            <stop offset="1" stop-color="#8aafff"/>
          </linearGradient>
        </defs>
        <g fill="none" stroke="url(#fr-wave)" stroke-width="1.3">{curves}</g>
        <g fill="#adfff4"><circle cx="320" cy="100" r="4"/>
          <circle cx="510" cy="38" r="3"/><circle cx="575" cy="154" r="2"/></g>
      </svg>
      <div class="fr-kicker"><span></span> FRACTUS &nbsp; / &nbsp; UPC AI4CI</div>
      <h1>Patent Intelligence</h1>
      <p>Explore patents, trace claims and compare technical evidence.</p>
    </header>""")


def action_intro(icon, label, hint):
    paths = {
        "folder_open": '<path d="M3 19V5h7l2 3h9v3M3 19l3-8h16l-3 8z"/>',
        "account_tree": '<rect x="9" y="2" width="6" height="6" rx="1"/><path d="M12 8v4M5 16v-4h14v4"/><rect x="2" y="16" width="6" height="6" rx="1"/><rect x="16" y="16" width="6" height="6" rx="1"/>',
        "manage_search": '<circle cx="10" cy="10" r="7"/><path d="m15 15 6 6M7 10l2 2 4-4"/>',
    }
    # Labels and paths come exclusively from the static home page shortcuts.
    st.html(f"""
    <div class="fr-action">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"
           stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{paths[icon]}</svg>
      <h3>{label}</h3>
    </div><p class="fr-hint">{hint}</p>""")
