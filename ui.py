# import streamlit as st
# import requests
# from PIL import Image
# import os

# API_URL = "http://127.0.0.1:8000/search"

# st.set_page_config(page_title="Jewellery Search", page_icon="💎", layout="wide")

# # ✅ Minimal clean CSS (won’t break theme)
# st.markdown(
#     """
#     <style>
#     .block-container { padding-top: 0.8rem; }
#     img { border-radius: 12px; }
#     </style>
#     """,
#     unsafe_allow_html=True
# )

# # ✅ Simple header
# st.title("💎 Jewellery Search")
# st.caption("Search jewellery images using your Milvus + Gemini embeddings API")

# # ✅ Inputs
# query = st.text_input("Search query", "bangles with stone")
# k = st.slider("Top results", 1, 12, 6)

# # ✅ Search button
# if st.button("Search", use_container_width=True):
#     try:
#         with st.spinner("Searching..."):
#             res = requests.post(API_URL, json={"query": query, "k": k}, timeout=60)
#             res.raise_for_status()
#             results = res.json()

#         if not results:
#             st.warning("No results found")
#         else:
#             st.success(f"Found {len(results)} results")

#             cols = st.columns(3)
#             for idx, item in enumerate(results):
#                 img_path = item.get("image_path")

#                 with cols[idx % 3]:
#                     if img_path and os.path.exists(img_path):
#                         img = Image.open(img_path)
#                         st.image(img, use_container_width=True)
#                     else:
#                         st.warning("Image not found")

#                     st.caption(f"Result #{idx+1}")
#                     st.text(img_path or "")

#     except Exception as e:
#         st.error(f"Error: {e}")


import streamlit as st
import requests
from PIL import Image
import os
import hmac

API_URL = "http://127.0.0.1:8000/search"

st.set_page_config(page_title="Aura Image Gallery", page_icon="💎", layout="wide")

# ---------------------------
# TEMP AUTH (username+pass)
# ---------------------------
def check_login():
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False

    if st.session_state.authenticated:
        return True

    st.title("🔐 Login")
    st.caption("Enter username and password to continue")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    # ✅ Set these in env for better safety
    # export APP_USERNAME="admin"
    # export APP_PASSWORD="admin123"
    expected_user = os.getenv("APP_USERNAME", "admin")
    expected_pass = os.getenv("APP_PASSWORD", "admin")

    if st.button("Login", use_container_width=True):
        if hmac.compare_digest(username, expected_user) and hmac.compare_digest(password, expected_pass):
            st.session_state.authenticated = True
            st.success("Login successful ✅")
            st.rerun()
        else:
            st.error("Invalid username or password ❌")

    return False


# stop app until logged in
if not check_login():
    st.stop()

# ✅ Logout
col1, col2 = st.columns([8, 2])
with col2:
    if st.button("Logout"):
        st.session_state.authenticated = False
        st.rerun()

# ✅ Minimal clean CSS
st.markdown(
    """
    <style>
    .block-container { padding-top: 0.8rem; }
    img { border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True
)

# ✅ App UI
st.title("Aura Image Gallery")
st.caption("Search jewellery images using your Milvus + Gemini embeddings API")

query = st.text_input("Search query", "bangles with stone")
k = st.slider("Top results", 1, 12, 6)

if st.button("Search", use_container_width=True):
    try:
        with st.spinner("Searching..."):
            res = requests.post(API_URL, json={"query": query, "k": k}, timeout=60)
            res.raise_for_status()
            results = res.json()

        if not results:
            st.warning("No results found")
        else:
            st.success(f"Found {len(results)} results")

            cols = st.columns(3)
            for idx, item in enumerate(results):
                img_path = item.get("image_path")

                with cols[idx % 3]:
                    if img_path and os.path.exists(img_path):
                        img = Image.open(img_path)
                        st.image(img, use_container_width=True)
                    else:
                        st.warning("Image not found")

                    st.caption(f"Result #{idx+1}")
                    st.text(img_path or "")

    except Exception as e:
        st.error(f"Error: {e}")
