
import streamlit as st
import fitz
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from io import BytesIO


# ============================================================
# 1. POWERPOINT TEXT EXTRACTION FUNCTION
# ============================================================

def extract_shape_text(shape):
    """
    Extract text from PowerPoint shapes, tables,
    and grouped shapes recursively.
    """

    extracted = []

    # Normal text boxes
    if shape.has_text_frame:
        text = shape.text.strip()

        if text:
            extracted.append(text)

    # PowerPoint tables
    if shape.has_table:
        for row in shape.table.rows:

            cells = [
                cell.text.strip()
                for cell in row.cells
                if cell.text.strip()
            ]

            if cells:
                extracted.append(" | ".join(cells))

    # Grouped shapes
    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:

        for child in shape.shapes:
            extracted.extend(extract_shape_text(child))

    return extracted


# ============================================================
# 2. STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="🤖",
    layout="wide"
)


# ============================================================
# 3. APPLICATION HEADER
# ============================================================

st.title("🤖 AI Document Knowledge Assistant")

st.write(
    "Upload PDF and PowerPoint documents "
    "and explore their contents."
)


# ============================================================
# 4. DOCUMENT UPLOAD
# ============================================================

uploaded_files = st.file_uploader(
    "Upload your documents",
    type=["pdf", "pptx"],
    accept_multiple_files=True
)


# ============================================================
# 5. PROCESS UPLOADED DOCUMENTS
# ============================================================

if uploaded_files:

    for uploaded_file in uploaded_files:

        st.divider()

        st.header(uploaded_file.name)

        file_bytes = uploaded_file.getvalue()

        # ----------------------------------------------------
        # 5.1 PDF PROCESSING
        # ----------------------------------------------------

        if uploaded_file.name.lower().endswith(".pdf"):

            try:

                document = fitz.open(
                    stream=file_bytes,
                    filetype="pdf"
                )

                st.success(
                    f"PDF loaded successfully: "
                    f"{len(document)} pages"
                )

                extracted_pages = 0

                for page_number, page in enumerate(document):

                    page_text = page.get_text("text").strip()

                    with st.expander(
                        f"Page {page_number + 1}"
                    ):

                        if page_text:

                            st.write(page_text)
                            extracted_pages += 1

                        else:

                            st.warning(
                                "No extractable text found "
                                "on this page. It may contain "
                                "scanned images."
                            )

                st.info(
                    f"Text extracted from "
                    f"{extracted_pages} of {len(document)} pages."
                )

                document.close()

            except Exception as error:

                st.error(
                    f"Error processing PDF: {error}"
                )

        # ----------------------------------------------------
        # 5.2 POWERPOINT PROCESSING
        # ----------------------------------------------------

        elif uploaded_file.name.lower().endswith(".pptx"):

            try:

                presentation = Presentation(
                    BytesIO(file_bytes)
                )

                total_slides = len(presentation.slides)

                st.success(
                    f"PowerPoint loaded successfully: "
                    f"{total_slides} slides"
                )

                extracted_slides = 0
                empty_slides = []

                for slide_number, slide in enumerate(
                    presentation.slides
                ):

                    slide_text = []

                    # Extract text from all shapes
                    for shape in slide.shapes:

                        slide_text.extend(
                            extract_shape_text(shape)
                        )

                    # Display slide contents
                    with st.expander(
                        f"Slide {slide_number + 1}"
                    ):

                        if slide_text:

                            st.write(
                                "\n\n".join(slide_text)
                            )

                            extracted_slides += 1

                        else:

                            st.warning(
                                "No extractable text found. "
                                "This slide may contain images, "
                                "SmartArt or unsupported objects."
                            )

                            empty_slides.append(
                                slide_number + 1
                            )

                # Extraction summary
                st.divider()

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Slides",
                    total_slides
                )

                col2.metric(
                    "Slides With Text",
                    extracted_slides
                )

                col3.metric(
                    "Slides Without Text",
                    len(empty_slides)
                )

                if empty_slides:

                    st.warning(
                        "Slides requiring further inspection: "
                        + ", ".join(
                            map(str, empty_slides)
                        )
                    )

                else:

                    st.success(
                        "Text extraction completed "
                        "for all slides."
                    )

            except Exception as error:

                st.error(
                    f"Error processing PowerPoint: {error}"
                )


# ============================================================
# 6. APPLICATION FOOTER
# ============================================================

st.divider()

st.caption(
    "AI Document Knowledge Assistant | "
    "PDF and PowerPoint Document Reader"
)
