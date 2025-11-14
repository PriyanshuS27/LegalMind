# ===================== Imports =====================
import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
import tempfile
import os
import fitz
import docx2txt
import pytesseract
from io import BytesIO
from PIL import Image
from deep_translator import GoogleTranslator
from agents import (
    init_contract_review_agent,
    init_legal_research_agent,
    init_risk_assessment_agent,
    init_compliance_check_agent,
    init_custom_query_agent,
    init_ocr_agent,
    NIM_MODEL
)
# from langchain_nvidia_nim import ChatNVIDIA  # NVIDIA NIM LLM chat model for natural language processing

# ===================== Set Embedding Model and Tesseract Path =====================
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ===================== Custom CSS Setup =====================
def set_custom_css():
    st.markdown(
        """
        <style>
            /* Overall gradient background with a subtle blue effect */
            body, .stApp {
                background: linear-gradient(135deg, #f8f9fa, #cce4ff, #f8f9fa) !important;
                font-family: 'Roboto', sans-serif;
            }
            /* Remove default container padding to enhance the gradient appearance */
            .block-container {
                padding: 1rem 2rem;
            }
            /* Left-aligned Title styling */
            .stTitle {
                font-weight: 700 !important;
                font-size: 3rem !important;
                color: #2e3a59 !important;
                text-shadow: 1px 1px 2px rgba(0,0,0,0.4);
                text-align: left;
            }
            /* Style for the byline below the title */
            .byline {
                font-size: 1.2rem;
                color: #2e3a59;
                font-style: italic;
                text-align: left;
                max-width: 94%;
            }
            /* Hide any Streamlit horizontal dividers */
            hr, .stDivider {
                display: none !important;
            }
            /* Upload Box Styling */
            div.stFileUploader {
                background: rgba(255, 255, 255, 0.7) !important;
                border: 1px solid #ccc;
                padding: 10px;
                border-radius: 8px;
            }
            /* Button Styling */
            div.stButton > button {
                background-color: #4CAF50 !important;
                color: white !important;
                border-radius: 8px;
                border: none;
                padding: 10px 20px;
                font-weight: bold;
                transition: background-color 0.3s ease-in-out;
            }
            div.stButton > button:hover {
                background-color: #66bb6a !important;
            }
            /* Text area styling */
            .stTextArea textarea {
                background: rgba(255, 255, 255, 0.8) !important;
                color: #333 !important;
                border: 1px solid #ccc !important;
                border-radius: 8px;
            }
            /* GIF container styling */
            .gif-container {
                display: flex;
                justify-content: center;
                margin-top: 50px;
                margin-bottom: 20px;
            }
            .gif-container img {
                width: 100%;
                max-width: 1100px;
                height: 220px;
                object-fit: cover;
                border-radius: 8px;
                box-shadow: 0 4px 8px rgba(0,0,0,0.3);
            }
            /* Custom styling for sub-headers */
            h2, h3, h4, h5 {
                color: #2e3a59;
                text-align: left;
                margin-left: 50px;
            }
        </style>
        """,
        unsafe_allow_html=True
    )

# ===================== Document Processing Function =====================
def process_document(uploaded_file):
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
        file_content = uploaded_file.read()
        persist_directory = tempfile.mkdtemp()
        file_type = uploaded_file.name.split('.')[-1].lower()

        if file_type == 'pdf':
            with BytesIO(file_content) as file_stream:
                doc = fitz.open(stream=file_stream, filetype="pdf")
                texts = [page.get_text() for page in doc]
                text_content = "\n".join(texts)
        elif file_type == 'docx':
            temp_file_path = os.path.join(persist_directory, "temp_document.docx")
            with open(temp_file_path, "wb") as f:
                f.write(file_content)
            text_content = docx2txt.process(temp_file_path)
            os.remove(temp_file_path)
        elif file_type == 'txt':
            text_content = file_content.decode('utf-8')
        elif file_type in ['png', 'jpg', 'jpeg']:
            temp_image_path = os.path.join(persist_directory, "temp_image." + file_type)
            with open(temp_image_path, "wb") as f:
                f.write(file_content)
            image = Image.open(temp_image_path)
            text_content = pytesseract.image_to_string(image)
            os.remove(temp_image_path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=50, length_function=len)
        chunks = text_splitter.split_text(text_content)

        vector_store = Chroma.from_texts(texts=chunks, embedding=embeddings, persist_directory=persist_directory)
        st.write("Document loaded into vector store.")
        return vector_store, file_type, text_content

    except Exception as e:
        import traceback
        st.error(f"Detailed error: {str(e)}\n{traceback.format_exc()}")
        raise Exception(f"Error processing document: {str(e)}")

# ===================== Session State Initialization =====================
def init_session_state():
    if 'vector_store' not in st.session_state:
        st.session_state.vector_store = None
    if 'agent' not in st.session_state:
        st.session_state.agent = None
    if 'file_type' not in st.session_state:
        st.session_state.file_type = None
    if 'ocr_text' not in st.session_state:
        st.session_state.ocr_text = None
    if 'document_content' not in st.session_state:
        st.session_state.document_content = None
    if 'analysis_complete' not in st.session_state:
        st.session_state.analysis_complete = False

# ===================== Search and Translation Functions =====================
def search_vector_store(query, vector_store):
    return vector_store.similarity_search(query, k=1)

def translate_text(text, target_lang_code):
    if target_lang_code == "en":
        return text
    translator = GoogleTranslator(source='en', target=target_lang_code)
    return translator.translate(text)

# ===================== Main Function =====================
def main():
    st.set_page_config(page_title="LegalMindAi", layout="wide")
    set_custom_css()

    # -------------------- GIF Banner --------------------
    st.markdown(
        """
        <div class="gif-container">
            <img src="https://media1.giphy.com/media/v1.Y2lkPTc5MGI3NjExMmJnZ2xpN3Z3M296NmRqcGpsZ2d3eXhpY3RteGtzejdkY3Z6dzZsbCZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/doXBzUFJRxpaUbuaqz/giphy.gif" alt="Banner GIF">
        </div>
        """,
        unsafe_allow_html=True
    )

    # -------------------- Title and Byline --------------------
    col1, col2, col3 = st.columns([0.3, 1, 7])
    with col1:
        pass
    with col2:
        st.image("legalogo.png", width=150)
    with col3:
        st.markdown("<h1 class='stTitle'>AI-Driven Legal Compliance Assistant ~ <br> Smarter. Faster. Unstoppable</h1>", unsafe_allow_html=True)
        st.markdown("<p class='byline'>Our AI-driven Legal Document Review Agent harnesses the transformative power of artificial intelligence to revolutionize the review process, promising unparalleled accuracy and speed in dissecting complex legal documents.</p>", unsafe_allow_html=True)

    init_session_state()

    # -------------------- Document Upload Section --------------------
    st.markdown("<h2>Upload Your Document</h2>", unsafe_allow_html=True)
    col_upload = st.columns(1)[0]
    with col_upload:
        uploaded_file = st.file_uploader("Supported formats: PDF, DOCX, TXT, PNG, JPG, JPEG", type=['pdf', 'docx', 'txt', 'png', 'jpg', 'jpeg'])

    if uploaded_file:
        with st.spinner(f"Processing {uploaded_file.name}..."):
            try:
                vector_store, file_type, text_content = process_document(uploaded_file)
                st.session_state.vector_store = vector_store
                st.session_state.file_type = file_type
                st.session_state.document_content = text_content

                # -------------------- OCR Processing for Images --------------------
                if file_type in ['png', 'jpg', 'jpeg']:
                    st.session_state.agent = init_ocr_agent(vector_store)
                    combined_query = "Extract text from the document and provide a basic analysis."
                    search_results = search_vector_store(combined_query, vector_store)
                    document_content = "\n".join([result.page_content for result in search_results])
                    response = st.session_state.agent["executor"].chat.completions.create(
                        model=NIM_MODEL,
                        messages=[
                            {"role": "user", "content": f"{combined_query}\n\nDocument Content:\n{document_content}"}
                        ]
                    )
                    if response and hasattr(response, "choices") and response.choices:
                        ocr_result = response.choices[0].message.content
                        st.session_state.ocr_text = ocr_result
                        st.markdown("### OCR Results")
                        st.markdown(ocr_result)
                    else:
                        st.warning("No OCR response received.")
                st.success(f"✅ {uploaded_file.name} processed successfully!")
            except Exception as e:
                st.error(f"Error: {str(e)}")

    # -------------------- Analysis Options Section --------------------
    if st.session_state.vector_store:
        st.markdown("<h2>Analysis Options</h2>", unsafe_allow_html=True)
        col_analysis = st.columns(1)[0]
        with col_analysis:
            if st.session_state.file_type not in ['png', 'jpg', 'jpeg'] or st.session_state.ocr_text:
                language = st.selectbox("Select Output Language", ["English", "Spanish", "French", "German", "Chinese (Simplified)", "Japanese", "Russian", "Hindi"])
                language_codes = {
                    "English": "en",
                    "Spanish": "es",
                    "French": "fr",
                    "German": "de",
                    "Chinese (Simplified)": "zh-CN",
                    "Japanese": "ja",
                    "Russian": "ru",
                    "Hindi": "hi"
                }

                analysis_type = st.selectbox("Select Analysis Type", ["Contract Review", "Legal Research", "Risk Assessment", "Compliance Check", "Custom Query"])

                analysis_configs = {
                    "Contract Review": {
                        "query": "Review this contract and identify key terms, obligations, and potential issues.",
                        "description": "Focus on clauses, obligations, and potential pitfalls."
                    },
                    "Legal Research": {
                        "query": "Research relevant cases and precedents related to this document.",
                        "description": "Check for relevant case law and legal precedents."
                    },
                    "Risk Assessment": {
                        "query": "Analyze potential legal risks and liabilities in this document.",
                        "description": "Identify liability exposure and risk factors."
                    },
                    "Compliance Check": {
                        "query": "Check this document for regulatory compliance issues.",
                        "description": "Assess compliance with relevant laws and regulations."
                    },
                    "Custom Query": {
                        "query": None,
                        "description": "Ask your own questions or run custom analysis."
                    }
                }

                st.info(f"**{analysis_configs[analysis_type]['description']}**")
                user_query = st.text_area("Enter your specific query:", help="Add any extra questions or points you want to address")

                if st.button("Analyze"):
                    if user_query or analysis_type != "Custom Query":
                        with st.spinner("Analyzing document..."):
                            try:
                                # -------------------- Agent Initialization Based on Analysis Type --------------------
                                if analysis_type == "Contract Review":
                                    st.session_state.agent = init_contract_review_agent(st.session_state.vector_store)
                                elif analysis_type == "Legal Research":
                                    st.session_state.agent = init_legal_research_agent(st.session_state.vector_store)
                                elif analysis_type == "Risk Assessment":
                                    st.session_state.agent = init_risk_assessment_agent(st.session_state.vector_store)
                                elif analysis_type == "Compliance Check":
                                    st.session_state.agent = init_compliance_check_agent(st.session_state.vector_store)
                                elif analysis_type == "Custom Query":
                                    st.session_state.agent = init_custom_query_agent(st.session_state.vector_store)

                                # -------------------- Combined Query Formulation --------------------
                                if analysis_type == "Legal Research":
                                    combined_query = f"""
                                    Primary Analysis Task: {analysis_configs[analysis_type]['query']}
                                    Additional User Query: {user_query if user_query else 'None'}
                                    Use the web search tool to find specific legal case precedents (focus on service contract clauses: termination, confidentiality, liability, governing law).
                                    Provide references from the document if possible.
                                    """
                                elif analysis_type == "Custom Query":
                                    combined_query = user_query.strip()
                                else:
                                    combined_query = f"""
                                    Primary Analysis Task: {analysis_configs[analysis_type]['query']}
                                    Additional User Query: {user_query if user_query else 'None'}
                                    Provide specific references from the document where possible.
                                    """

                                search_results = search_vector_store(combined_query, st.session_state.vector_store)
                                document_content = search_results[0].page_content if search_results else ""
                                response = st.session_state.agent["executor"].chat.completions.create(
                                    model=NIM_MODEL,
                                    messages=[
                                        {"role": "user", "content": f"{combined_query}\n\nDocument Content:\n{document_content}"}
                                    ]
                                )

                                st.markdown("### Analysis Results:")
                                if response and hasattr(response, "choices") and response.choices:
                                    final_message = response.choices[0].message.content
                                    import re
                                    # Remove <think>...</think> and similar tags
                                    final_message = re.sub(r'<think>.*?</think>', '', final_message, flags=re.DOTALL|re.IGNORECASE)
                                    # Try to extract after 'Final Answer:'
                                    match = re.search(r"Final Answer:(.*)", final_message, re.DOTALL)
                                    if match:
                                        final_message = match.group(1).strip()
                                    else:
                                        # Fallback: remove everything before last 'Observation:'
                                        obs_split = final_message.rsplit('Observation:', 1)
                                        if len(obs_split) > 1:
                                            final_message = obs_split[1].strip()
                                        else:
                                            # Remove all lines starting with 'Thought:', 'Action:', 'Observation:'
                                            filtered_lines = []
                                            for line in final_message.splitlines():
                                                if not (line.strip().startswith('Thought:') or line.strip().startswith('Action:') or line.strip().startswith('Observation:')):
                                                    filtered_lines.append(line)
                                            final_message = '\n'.join(filtered_lines).strip()
                                    if final_message.strip():
                                        translated_message = translate_text(final_message, language_codes[language])
                                        st.markdown(translated_message)
                                    else:
                                        st.warning("The analysis returned no content.")
                                else:
                                    st.warning("No response received from the agent.")
                            except Exception as e:
                                st.error(f"Error during analysis: {str(e)}")
                    else:
                        st.warning("Please enter a query for Custom Query or select another analysis type")

if __name__ == "__main__":
    main()
