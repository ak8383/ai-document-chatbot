
import streamlit as st
import fitz
import pytesseract

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from io import BytesIO
from PIL import Image


# ============================================================
# 1. CONFIGURATION
# ============================================================

OCR_LANGUAGES = "ara+eng"
OCR_CONFIG = "--psm 6"


# ============================================================
# 2. OCR FUNCTION
# ============================================================

def perform_ocr(image_bytes):
    """
    Extract Arabic and English text from an image.
    """

    try:
        image = Image.open(BytesIO(image_bytes))
        image = image.convert("RGB")

        extracted_text = pytesseract.image_to_string(
            image,
            lang=OCR_LANGUAGES,
            config=OCR_CONFIG
        )

        return extracted_text.strip()

    except Exception as error:
        return f"OCR Error: {error}"


# ============================================================
# 3. POWERPOINT EXTRACTION FUNCTION
# ============================================================

def extract_shape_content(shape):
    """
    Extract text from:
    - Normal text boxes
    - PowerPoint tables
    - Grouped shapes
    - Embedded images using OCR
    """

    extracted_text = []
    ocr_text = []

    # Normal text boxes
    if shape.has_text_frame:

        text = shape.text.strip()

        if text:
            extracted_text.append(text)

    # PowerPoint tables
    if shape.has_table:

        for row in shape.table.rows:

            cells = [
                cell.text.strip()
                for cell in row.cells
                if cell.text.strip()
            ]

            if cells:
                extracted_text.append(" | ".join(cells))

    # Embedded pictures
    if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:

        try:
            image_bytes = shape.image.blob

            image_text = perform_ocr(image_bytes)

            if image_text and not image_text.startswith("OCR Error:"):
                ocr_text.append(image_text)

        except Exception:
            pass

    # Grouped shapes
    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:

        for child in shape.shapes:

            child_text, child_ocr = extract_shape_content(child)

            extracted_text.extend(child_text)
            ocr_text.extend(child_ocr)

    return extracted_text, ocr_text


# ============================================================
# 4. STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="🤖",
    layout="wide"
)


# ============================================================
# 5. APPLICATION HEADER
# ============================================================

st.title("🤖 AI Document Knowledge Assistant")

st.write(
    "Upload PDF and PowerPoint documents "
    "and explore their contents."
)

st.caption(
    "Supports Arabic and English text extraction "
    "and OCR from images."
)


# ============================================================
# 6. DOCUMENT UPLOAD
# ============================================================

uploaded_files = st.file_uploader(
    "Upload your documents",
    type=["pdf", "pptx"],
    accept_multiple_files=True
)


# ============================================================
# 7. PROCESS UPLOADED DOCUMENTS
# ============================================================

if uploaded_files:

    for uploaded_file in uploaded_files:

        st.divider()

        st.header(uploaded_file.name)

        file_bytes = uploaded_file.getvalue()


        # ====================================================
        # 7.1 PDF PROCESSING
        # ====================================================

        if uploaded_file.name.lower().endswith(".pdf"):

            try:

                document = fitz.open(
                    stream=file_bytes,
                    filetype="pdf"
                )

                total_pages = len(document)

                st.success(
                    f"PDF loaded successfully: "
                    f"{total_pages} pages"
                )

                extracted_pages = 0
                ocr_pages = 0
                empty_pages = []

                progress = st.progress(0)

                for page_number, page in enumerate(document):

                    # Native PDF text extraction
                    page_text = page.get_text("text").strip()

                    ocr_result = ""

                    # OCR only when native text is unavailable
                    if not page_text:

                        with st.spinner(
                            f"Running OCR on PDF page "
                            f"{page_number + 1}..."
                        ):

                            pix = page.get_pixmap(
                                matrix=fitz.Matrix(2, 2),
                                alpha=False
                            )

                            image = Image.frombytes(
                                "RGB",
                                [pix.width, pix.height],
                                pix.samples
                            )

                            image_buffer = BytesIO()

                            image.save(
                                image_buffer,
                                format="PNG"
                            )

                            ocr_result = perform_ocr(
                                image_buffer.getvalue()
                            )

                    with st.expander(
                        f"Page {page_number + 1}"
                    ):

                        if page_text:

                            st.write(page_text)

                            st.caption(
                                "Extraction method: Native PDF text"
                            )

                            extracted_pages += 1

                        elif ocr_result and not ocr_result.startswith("OCR Error:"):

                            st.write(ocr_result)

                            st.caption(
                                "Extraction method: Arabic + English OCR"
                            )

                            extracted_pages += 1
                            ocr_pages += 1

                        elif ocr_result.startswith("OCR Error:"):

                            st.error(ocr_result)
                            empty_pages.append(page_number + 1)

                        else:

                            st.warning(
                                "No extractable text found "
                                "on this page."
                            )

                            empty_pages.append(page_number + 1)

                    progress.progress(
                        (page_number + 1) / total_pages
                    )

                document.close()

                # PDF summary
                st.divider()

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Total Pages",
                    total_pages
                )

                col2.metric(
                    "Pages Extracted",
                    extracted_pages
                )

                col3.metric(
                    "OCR Pages",
                    ocr_pages
                )

                col4.metric(
                    "Empty Pages",
                    len(empty_pages)
                )

                if empty_pages:

                    st.warning(
                        "Pages requiring further inspection: "
                        + ", ".join(map(str, empty_pages))
                    )

            except Exception as error:

                st.error(
                    f"Error processing PDF: {error}"
                )


        # ====================================================
        # 7.2 POWERPOINT PROCESSING
        # ====================================================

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
                ocr_slides = 0
                empty_slides = []

                progress = st.progress(0)

                for slide_number, slide in enumerate(
                    presentation.slides
                ):

                    slide_text = []
                    slide_ocr = []

                    # Extract text and OCR images
                    for shape in slide.shapes:

                        normal_text, image_text = (
                            extract_shape_content(shape)
                        )

                        slide_text.extend(normal_text)
                        slide_ocr.extend(image_text)

                    with st.expander(
                        f"Slide {slide_number + 1}"
                    ):

                        has_content = False

                        # Display native text
                        if slide_text:

                            st.markdown("**Extracted text:**")

                            st.write(
                                "\n\n".join(slide_text)
                            )

                            has_content = True

                        # Display OCR text
                        if slide_ocr:

                            if slide_text:
                                st.divider()

                            st.markdown(
                                "**Text extracted from images (OCR):**"
                            )

                            st.write(
                                "\n\n".join(slide_ocr)
                            )

                            st.caption(
                                "OCR language: Arabic + English"
                            )

                            has_content = True
                            ocr_slides += 1

                        if has_content:

                            extracted_slides += 1

                        else:

                            st.warning(
                                "No extractable text found. "
                                "This slide may contain unsupported "
                                "objects or images without readable text."
                            )

                            empty_slides.append(
                                slide_number + 1
                            )

                    progress.progress(
                        (slide_number + 1) / total_slides
                    )

                # PowerPoint summary
                st.divider()

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Total Slides",
                    total_slides
                )

                col2.metric(
                    "Slides With Text",
                    extracted_slides
                )

                col3.metric(
                    "Slides With OCR",
                    ocr_slides
                )

                col4.metric(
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
# 8. APPLICATION FOOTER
# ============================================================

st.divider()

st.caption(
    "AI Document Knowledge Assistant | "
    "PDF and PowerPoint Reader | "
    "Arabic & English OCR"
)
