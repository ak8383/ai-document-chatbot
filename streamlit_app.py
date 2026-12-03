
import streamlit as st
import fitz
from pptx import Presentation

st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Document Knowledge Assistant")

st.write(
    "Upload PDF and PowerPoint documents "
    "and explore their contents."
)

uploaded_files = st.file_uploader(
    "Upload your documents",
    type=["pdf", "pptx"],
    accept_multiple_files=True
)

if uploaded_files:
    for uploaded_file in uploaded_files:
        st.subheader(uploaded_file.name)

        if uploaded_file.name.endswith(".pdf"):
            document = fitz.open(
                stream=uploaded_file.read(),
                filetype="pdf"
            )

            st.success(
                f"PDF loaded: {len(document)} pages"
            )

            for page_number, page in enumerate(document):
                text = page.get_text()

                if text.strip():
                    with st.expander(
                        f"Page {page_number + 1}"
                    ):
                        st.write(text)

        elif uploaded_file.name.endswith(".pptx"):
            presentation = Presentation(
                uploaded_file
            )

            st.success(
                f"PowerPoint loaded: "
                f"{len(presentation.slides)} slides"
            )

            for slide_number, slide in enumerate(
                presentation.slides
            ):
                slide_text = "\n".join(
                    shape.text
                    for shape in slide.shapes
                    if shape.has_text_frame
                )

                with st.expander(
                    f"Slide {slide_number + 1}"
                ):
                    st.write(slide_text)
