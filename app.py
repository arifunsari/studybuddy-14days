"""StudyBuddy AI v0.2 dashboard."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from studybuddy.chains import (
    SummarizationError,
    build_chains,
    make_flashcards,
    select_summary_method,
    split_documents,
    summarise_chain,
)
from studybuddy.chat import SYSTEM_PROMPT, chat
from studybuddy.llm import get_cached_llm
from studybuddy.loaders import document_text, load_file, load_uploaded_file, load_webpage
from studybuddy.model_settings import (
    OPENAI_MODEL_LABELS,
    PROVIDERS,
    PROVIDER_IDS,
    configured_provider,
    list_ollama_models,
    missing_provider_setting,
    models_for_provider,
)
from studybuddy.provider_errors import provider_error_message
from studybuddy.rag import RAGError, ask_question
from studybuddy.token_usage import (
    UsageCaptureCallback,
    estimate_input_tokens,
    new_session_usage,
    record_successful_request,
    request_reservation,
)


st.set_page_config(
    page_title="StudyBuddy AI",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { --green:#008A24; --dark-green:#006B1B; --light-green:#E8F8EA;
      --ink:#151515; --muted:#626262; --border:#E3E6E3; --canvas:#F7F8F7; }
    .stApp { background:var(--canvas); color:var(--ink); }
    [data-testid="stHeader"] { background:transparent; }
    [data-testid="stSidebar"] { background:#fff; border-right:1px solid var(--border); }
    [data-testid="stSidebar"] > div:first-child { padding-top:1.15rem; }
    .block-container { max-width:1560px; padding:1rem 1.35rem 1rem; }
    .sb-sidebar-brand { display:flex; align-items:center; gap:.7rem; margin:.1rem .35rem 1.4rem; }
    .sb-mark { display:grid; place-items:center; flex:0 0 42px; width:42px; height:42px;
      border-radius:13px; background:var(--light-green); color:var(--dark-green);
      font-weight:850; font-size:1rem; letter-spacing:-.06em; }
    .sb-sidebar-brand strong { display:block; color:var(--ink); font-size:1.2rem; letter-spacing:-.04em; }
    .sb-sidebar-brand small { display:block; color:var(--muted); font-size:.76rem; margin-top:.08rem; }
    .sb-banner { position:relative; min-height:112px; overflow:hidden; display:flex; align-items:center;
      background:#fff; border:1px solid var(--border); border-radius:17px; padding:1.05rem 1.7rem;
      margin-bottom:1.05rem; box-shadow:0 3px 12px rgba(20,35,20,.035); }
    .sb-banner:after { content:""; position:absolute; right:0; top:0; height:100%; width:29%;
      background:linear-gradient(145deg,transparent 0 24%,#39d113 24% 55%,#078B2E 55% 100%);
      clip-path:polygon(38% 0,100% 0,100% 100%,0 100%); }
    .sb-banner:before { content:"AI"; position:absolute; z-index:1; right:14%; top:25%; width:72px; height:54px;
      display:grid; place-items:center; border:3px solid #51e038; border-radius:8px;
      background:#102117; box-shadow:0 3px 15px #078b2e66; color:#68ff54; font-weight:800; font-size:1.15rem; }
    .sb-eyebrow { color:var(--green); text-transform:uppercase; letter-spacing:.12em;
      font-size:.68rem; font-weight:800; margin-bottom:.15rem; }
    .studybuddy-section-header { display:flex; align-items:center; gap:.6rem; width:100%;
      background:linear-gradient(135deg,#008A24,#006B1B); color:#FFFFFF;
      padding:12px 16px; border-radius:12px; font-size:16px; font-weight:700;
      margin-bottom:14px; box-sizing:border-box; line-height:1.35; overflow-wrap:anywhere; }
    .studybuddy-section-header .sb-panel-icon { flex:0 0 32px; width:32px; height:32px;
      border-radius:9px; background:#E8F8EA; color:#006B1B; }
    .sb-banner h1 { color:var(--ink); font-weight:850; font-size:2rem; line-height:1.1;
      letter-spacing:-.045em; margin:0; }
    .sb-banner p { margin:.2rem 0 0; color:var(--muted); font-size:1rem; }
    .sb-section-title { border-left:5px solid var(--green); padding-left:.72rem; margin:.15rem 0 .2rem;
      color:var(--ink); font-size:1.65rem; line-height:1.2; font-weight:800; letter-spacing:-.035em; }
    .sb-intro { color:#343434; margin-bottom:.65rem; line-height:1.45; }
    .sb-panel-icon { display:inline-grid; place-items:center; width:34px; height:34px;
      border-radius:11px; background:var(--light-green); color:var(--green); font-weight:850; }
    [data-testid="stVerticalBlockBorderWrapper"] { background:#fff; border-color:var(--border); border-radius:16px; }
    [data-testid="stRadio"] label { padding:.56rem .65rem; border-radius:10px; }
    [data-testid="stRadio"] label:has(input:checked) { background:var(--green); }
    [data-testid="stRadio"] label:has(input:checked) p { color:#fff; font-weight:700; }
    [data-testid="stChatInput"] { border:1px solid #bdddc4; border-radius:13px; }
    [data-testid="stChatInput"]:focus-within { border-color:var(--green); box-shadow:0 0 0 2px #078b2e20; }
    [data-testid="stChatMessage"] { border:1px solid var(--border); border-radius:13px;
      padding:.5rem .8rem; margin:.4rem 0; background:#fff; }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] { font-size:.98rem; line-height:1.6; }
    .sb-welcome { border:1px solid #c9e9ce; border-radius:13px; background:#f1fbf2;
      padding:.85rem 1rem; margin:.2rem 0 .5rem; color:var(--ink); }
    .sb-welcome strong { color:var(--dark-green); }
    .sb-note { color:var(--muted); font-size:.76rem; line-height:1.4; }
    .sb-small-label { color:var(--muted); font-size:.78rem; }
    .sb-footer { color:var(--muted); font-size:.75rem; line-height:1.45; }
    div.stButton > button[kind="primary"] { background:var(--green); border-color:var(--green); }
    div.stButton > button[kind="primary"]:hover { background:var(--dark-green); border-color:var(--dark-green); }
    @media (max-width:900px) {
      .block-container { padding:.7rem .8rem 1rem; }
      .sb-banner { min-height:100px; padding:.9rem 1rem; }
      .sb-banner:after { width:20%; }
      .sb-banner:before { right:7%; width:53px; height:43px; }
      .sb-banner h1 { font-size:1.65rem; }
      .sb-section-title { font-size:1.4rem; }
    }
    @media (max-width:600px) {
      .sb-banner:after,.sb-banner:before { display:none; }
      .sb-banner { min-height:0; }
      .sb-banner h1 { font-size:1.5rem; }
    }
    </style>
    <div class="sb-banner">
      <div><div class="sb-eyebrow">Learn at your pace</div>
      <h1>StudyBuddy AI</h1><p>Your Personal AI Learning Assistant</p></div>
    </div>
    """,
    unsafe_allow_html=True,
)


def set_mode(mode_name: str) -> None:
    st.session_state.studybuddy_mode = mode_name


def queue_example(prompt: str) -> None:
    st.session_state.studybuddy_mode = "Chat"
    st.session_state.studybuddy_pending_prompt = prompt


def section_header(title: str, icon: str | None = None) -> None:
    """Render one of the app's fixed, trusted section labels."""
    icon_markup = f'<span class="sb-panel-icon">{icon}</span>' if icon else ""
    st.markdown(
        f'<div class="studybuddy-section-header">{icon_markup}<span>{title}</span></div>',
        unsafe_allow_html=True,
    )


def budget_from_environment() -> int:
    raw = os.getenv("STUDYBUDDY_TOKEN_BUDGET", "100000").strip()
    try:
        budget = int(raw)
    except ValueError as error:
        raise ValueError("STUDYBUDDY_TOKEN_BUDGET must be a positive whole number.") from error
    if budget <= 0:
        raise ValueError("STUDYBUDDY_TOKEN_BUDGET must be a positive whole number.")
    return budget


def context_window_from_environment() -> int:
    raw = os.getenv("STUDYBUDDY_CONTEXT_WINDOW_TOKENS", "4096").strip()
    try:
        budget = int(raw)
    except ValueError as error:
        raise ValueError(
            "STUDYBUDDY_CONTEXT_WINDOW_TOKENS must be a whole number of at least 1024."
        ) from error
    if budget < 1024:
        raise ValueError(
            "STUDYBUDDY_CONTEXT_WINDOW_TOKENS must be a whole number of at least 1024."
        )
    return budget


def show_provider_error(error: Exception, provider: str, model: str) -> None:
    st.error(provider_error_message(error, provider, model))


def can_request(reservation: int, remaining: int) -> bool:
    if remaining <= 0:
        st.error(
            "Your StudyBuddy token budget has been reached. Increase your configured "
            "budget or start a new usage period."
        )
        return False
    if reservation > remaining:
        st.warning(
            f"This request needs a safe reserve of about {reservation:,} tokens, "
            f"but only {remaining:,} remain in this session budget."
        )
        return False
    return True


if "studybuddy_usage" not in st.session_state:
    st.session_state.studybuddy_usage = new_session_usage()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "chat_timestamps" not in st.session_state:
    st.session_state.chat_timestamps = []
if "rag_history" not in st.session_state:
    st.session_state.rag_history = []
if "studybuddy_mode" not in st.session_state:
    st.session_state.studybuddy_mode = "Chat"

try:
    token_budget = budget_from_environment()
    budget_error = None
except ValueError as error:
    token_budget = 100000
    budget_error = str(error)

usage = st.session_state.studybuddy_usage
remaining_tokens = max(0, token_budget - usage["total_tokens"])

with st.sidebar:
    st.markdown(
        '<div class="sb-sidebar-brand"><span class="sb-mark">SB</span>'
        '<span><strong>StudyBuddy AI</strong><small>Your Personal AI Learning Assistant</small></span></div>',
        unsafe_allow_html=True,
    )
    st.radio(
        "Study modes",
        ("Chat", "Ask My Notes", "Explain", "Flashcards", "Summarise My Notes"),
        format_func=lambda value: {
            "Chat": "◉  Chat",
            "Ask My Notes": "📚  Ask My Notes",
            "Explain": "▤  Explain",
            "Flashcards": "▱  Flashcards",
            "Summarise My Notes": "▣  Summarise My Notes",
        }[value],
        label_visibility="collapsed",
        key="studybuddy_mode",
    )
    st.divider()
    section_header("MODEL & SETTINGS")
    provider_name = st.selectbox(
        "AI Provider",
        PROVIDERS,
        index=PROVIDERS.index(configured_provider()),
        key="studybuddy_provider",
    )
    cached_ollama_models = st.cache_data(ttl=20, show_spinner=False)(list_ollama_models)()
    model_options = models_for_provider(provider_name, cached_ollama_models)
    model_key = f"studybuddy_model_{PROVIDER_IDS[provider_name]}"
    if model_key in st.session_state and st.session_state[model_key] not in model_options:
        del st.session_state[model_key]
    selected_model = None
    if model_options:
        default_name = {
            "OpenAI": os.getenv("OPENAI_MODEL") or "gpt-6-luna",
            "Ollama": os.getenv("OLLAMA_MODEL", ""),
            "Groq": os.getenv("GROQ_MODEL") or "openai/gpt-oss-20b",
            "NVIDIA": os.getenv("DEFAULT_MODEL") or os.getenv("MODEL_MEDIUM", ""),
        }[provider_name]
        default_index = model_options.index(default_name) if default_name in model_options else 0
        selected_model = st.selectbox(
            "AI Model",
            model_options,
            index=default_index,
            format_func=(
                lambda model_id: OPENAI_MODEL_LABELS[model_id]
                if provider_name == "OpenAI"
                else model_id
            ),
            key=model_key,
        )
    else:
        st.warning("No model is available for this provider. Check the local service or model configuration.")

    setting_error = missing_provider_setting(provider_name)
    if setting_error:
        st.caption(setting_error)
    elif selected_model:
        display_model = OPENAI_MODEL_LABELS.get(selected_model, selected_model)
        st.caption(f"Active: **{provider_name} / {display_model}**")
    section_header("CONVERSATION")
    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.chat_timestamps = []
        st.session_state.rag_history = []
        st.rerun()
    st.markdown(
        '<div style="margin-top:1.6rem;padding:.8rem;border-radius:13px;background:#eef9ef">'
        '<strong>StudyBuddy AI v0.2</strong><br><span class="sb-footer">Built with Python,<br>LangChain &amp; Streamlit</span></div>',
        unsafe_allow_html=True,
    )

if budget_error:
    st.sidebar.error(budget_error)

st.session_state.active_provider = PROVIDER_IDS[provider_name]
st.session_state.active_model = selected_model

left, right = st.columns([2.55, 1], gap="medium")

with left:
    st.markdown(
        '<div class="sb-section-title">What would you like to learn today?</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sb-intro">Ask questions, understand complex concepts, and prepare for your exams '
        'with your personal AI learning assistant.</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.studybuddy_mode == "Chat":
        history = st.session_state.chat_history
        if not history:
            st.markdown(
                '<div class="sb-welcome"><strong>Welcome to your study space.</strong> '
                'Ask a question below to get started.</div>',
                unsafe_allow_html=True,
            )
        with st.container(border=True):
            if not history:
                st.caption("Your conversation will appear here. StudyBuddy is ready when you are.")
            turn_index = 0
            for message in history:
                if isinstance(message, HumanMessage):
                    timestamp = (
                        st.session_state.chat_timestamps[turn_index]
                        if turn_index < len(st.session_state.chat_timestamps)
                        else ""
                    )
                    with st.chat_message("user", avatar="👤"):
                        speaker, sent_time = st.columns([5, 1])
                        speaker.markdown("**You**")
                        sent_time.caption(timestamp)
                        st.markdown(message.content)
                elif isinstance(message, AIMessage):
                    timestamp = (
                        st.session_state.chat_timestamps[turn_index]
                        if turn_index < len(st.session_state.chat_timestamps)
                        else ""
                    )
                    with st.chat_message("assistant", avatar="🟩"):
                        speaker, sent_time = st.columns([5, 1])
                        speaker.markdown("**StudyBuddy AI**")
                        sent_time.caption(timestamp)
                        st.markdown(message.content)
                    turn_index += 1

        pending_prompt = st.session_state.pop("studybuddy_pending_prompt", None)
        section_header("Ask StudyBuddy anything")
        with st.container(border=True):
            typed_prompt = st.chat_input(
                "Ask a question about AI, Machine Learning, Python...",
                key="studybuddy_question",
            )
        user_text = pending_prompt or typed_prompt
        if user_text:
            prompt_context = "\n".join(
                [SYSTEM_PROMPT, *[str(message.content) for message in history], user_text]
            )
            estimated_input = estimate_input_tokens(prompt_context)
            reservation = request_reservation(prompt_context, 512)
            if not selected_model:
                st.error("Select an available model before sending a question.")
            elif setting_error:
                st.error(setting_error)
            elif budget_error:
                st.error(budget_error)
            elif can_request(reservation, remaining_tokens):
                capture = UsageCaptureCallback()
                try:
                    model = get_cached_llm(PROVIDER_IDS[provider_name], selected_model)
                    with st.spinner("StudyBuddy is thinking..."):
                        response, updated_history = chat(
                            history,
                            user_text,
                            llm=model,
                            config={"callbacks": [capture]},
                        )
                    st.session_state.chat_history = updated_history
                    st.session_state.chat_timestamps.append(
                        datetime.now().strftime("%I:%M %p")
                    )
                    st.session_state.chat_timestamps = st.session_state.chat_timestamps[-2:]
                    record_successful_request(
                        usage, capture, provider=PROVIDER_IDS[provider_name],
                        model=selected_model, mode="Chat", estimated_input=estimated_input,
                        output_reserve=512,
                    )
                    st.session_state.studybuddy_usage = usage
                    st.rerun()
                except Exception as error:
                    show_provider_error(error, provider_name, selected_model)

    elif st.session_state.studybuddy_mode == "Ask My Notes":
        section_header("Ask My Notes 📚")
        st.markdown(
            '<div class="sb-intro">Ask questions directly from your indexed study documents. '
            'StudyBuddy answers strictly from your notes and cites the exact source files and pages.</div>',
            unsafe_allow_html=True,
        )
        rag_history = st.session_state.rag_history
        if not rag_history:
            st.markdown(
                '<div class="sb-welcome"><strong>Grounded RAG Q&amp;A.</strong> '
                'Ask a question about the files indexed in your StudyBuddy Chroma knowledge base.</div>',
                unsafe_allow_html=True,
            )
        with st.container(border=True):
            if not rag_history:
                st.caption("Your grounded Q&A history will appear here with expandable source citations.")
            for turn in rag_history:
                with st.chat_message("user", avatar="👤"):
                    speaker, sent_time = st.columns([5, 1])
                    speaker.markdown("**You**")
                    sent_time.caption(turn.get("timestamp", ""))
                    st.markdown(turn["question"])
                with st.chat_message("assistant", avatar="🟩"):
                    st.markdown("**StudyBuddy AI**")
                    st.markdown(turn["answer"])
                    sources = turn.get("sources") or []
                    with st.expander("Sources Used"):
                        if sources:
                            for src in sources:
                                st.markdown(f"- **{src['source']}**  \n  Page: `{src['page']}`")
                        else:
                            st.caption("No matching sources were cited for this response.")

        rag_question = st.chat_input(
            "Ask a question about your indexed notes...",
            key="rag_question_input",
        )
        if rag_question is not None:
            cleaned_q = rag_question.strip()
            if not cleaned_q:
                st.warning("Please enter a question before submitting.")
            elif not selected_model:
                st.error("Select an available model before asking your notes.")
            elif setting_error:
                st.error(setting_error)
            elif budget_error:
                st.error(budget_error)
            else:
                estimated_input = estimate_input_tokens(cleaned_q) + 900
                output_reserve = 512
                if can_request(estimated_input + output_reserve, remaining_tokens):
                    capture = UsageCaptureCallback()
                    try:
                        model = get_cached_llm(PROVIDER_IDS[provider_name], selected_model)
                        with st.spinner("Searching your notes and generating a grounded answer..."):
                            result = ask_question(
                                cleaned_q,
                                llm=model,
                                config={"callbacks": [capture]},
                            )
                        st.session_state.rag_history.append(
                            {
                                "question": cleaned_q,
                                "answer": result["answer"],
                                "sources": result["sources"],
                                "timestamp": datetime.now().strftime("%I:%M %p"),
                            }
                        )
                        record_successful_request(
                            usage, capture, provider=PROVIDER_IDS[provider_name],
                            model=selected_model, mode="Ask My Notes",
                            estimated_input=estimated_input, output_reserve=output_reserve,
                        )
                        st.session_state.studybuddy_usage = usage
                        st.rerun()
                    except (RAGError, ValueError) as error:
                        st.error(str(error))
                    except Exception as error:
                        show_provider_error(error, provider_name, selected_model)

    elif st.session_state.studybuddy_mode == "Explain":
        section_header("Explain a topic")
        topic = st.text_input("Topic to explain", placeholder="For example: neural networks")
        if st.button("Explain Topic", type="primary", disabled=not topic.strip()):
            prompt_context = f"Explain {topic.strip()} for a beginner, then create three revision bullets."
            estimated_input = estimate_input_tokens(prompt_context)
            output_reserve = 1024
            reservation = request_reservation(
                prompt_context, output_reserve, followup_prompt_reserve=220
            )
            if not selected_model:
                st.error("Select an available model before requesting an explanation.")
            elif setting_error:
                st.error(setting_error)
            elif budget_error:
                st.error(budget_error)
            elif can_request(reservation, remaining_tokens):
                capture = UsageCaptureCallback()
                try:
                    model = get_cached_llm(PROVIDER_IDS[provider_name], selected_model)
                    with st.spinner("Putting the idea into clear, simple words..."):
                        _, study_chain = build_chains(model)
                        result = study_chain.invoke(
                            {"topic": topic.strip(), "level": "beginner"},
                            config={"callbacks": [capture]},
                        )
                    st.session_state.last_explanation = (topic.strip(), result)
                    record_successful_request(
                        usage, capture, provider=PROVIDER_IDS[provider_name],
                        model=selected_model, mode="Explain", estimated_input=estimated_input,
                        output_reserve=output_reserve,
                    )
                    st.session_state.studybuddy_usage = usage
                    st.rerun()
                except Exception as error:
                    show_provider_error(error, provider_name, selected_model)
        if st.session_state.get("last_explanation"):
            result_topic, explanation = st.session_state.last_explanation
            st.markdown(f"#### Explanation: {result_topic}")
            with st.container(border=True):
                st.markdown(explanation)

    elif st.session_state.studybuddy_mode == "Flashcards":
        section_header("Create revision flashcards")
        topic = st.text_input("Flashcard topic", placeholder="For example: prompt engineering")
        if st.button("Generate Flashcards", type="primary", disabled=not topic.strip()):
            prompt_context = f"Create exactly five accurate study flashcards about {topic.strip()}."
            estimated_input = estimate_input_tokens(prompt_context)
            output_reserve = 512
            reservation = request_reservation(prompt_context, output_reserve)
            if not selected_model:
                st.error("Select an available model before generating flashcards.")
            elif setting_error:
                st.error(setting_error)
            elif budget_error:
                st.error(budget_error)
            elif can_request(reservation, remaining_tokens):
                capture = UsageCaptureCallback()
                try:
                    model = get_cached_llm(PROVIDER_IDS[provider_name], selected_model)
                    with st.spinner("Creating your study cards..."):
                        cards = make_flashcards(
                            topic.strip(), llm=model,
                            config={"callbacks": [capture]},
                        )
                    st.session_state.last_flashcards = (topic.strip(), cards)
                    record_successful_request(
                        usage, capture, provider=PROVIDER_IDS[provider_name],
                        model=selected_model, mode="Flashcards", estimated_input=estimated_input,
                        output_reserve=output_reserve,
                    )
                    st.session_state.studybuddy_usage = usage
                    st.rerun()
                except Exception as error:
                    show_provider_error(error, provider_name, selected_model)
        if st.session_state.get("last_flashcards"):
            cards_topic, cards = st.session_state.last_flashcards
            st.markdown(f"#### Flashcards: {cards_topic}")
            for index, card in enumerate(cards.flashcards, start=1):
                with st.expander(f"{index}. {card.question}"):
                    st.markdown("**Answer**")
                    st.write(card.answer)

    else:
        st.markdown(
            '<div class="sb-section-title">Understand Your Documents with AI</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="sb-intro">Upload or select your study materials and let StudyBuddy turn '
            'lengthy documents into clear, easy-to-understand summaries.</div>',
            unsafe_allow_html=True,
        )
        document_type = st.selectbox(
            "Select Document Type",
            ("PDF Document", "Text File (.txt)", "CSV File", "Webpage URL"),
            key="summary_document_type",
        )
        documents = []
        file_names = []
        total_size = 0
        if document_type == "Webpage URL":
            webpage_url = st.text_input(
                "Webpage URL", placeholder="https://example.com/article", key="summary_url"
            ).strip()
            if webpage_url:
                try:
                    from urllib.parse import urlsplit

                    parsed_url = urlsplit(webpage_url)
                    valid_url = parsed_url.scheme in {"http", "https"} and bool(parsed_url.hostname)
                except ValueError:
                    valid_url = False
                if valid_url:
                    file_names = [webpage_url]
                else:
                    st.warning("Enter a valid URL beginning with http:// or https://.")
        else:
            extension = {
                "PDF Document": "pdf",
                "Text File (.txt)": "txt",
                "CSV File": "csv",
            }[document_type]
            upload_source = st.radio(
                "Document source", ("Upload from computer", "Project data"),
                horizontal=True, key="summary_source_kind",
            )
            uploaded_files = []
            if upload_source == "Upload from computer":
                uploaded_files = st.file_uploader(
                    "Upload study document(s)", type=[extension], accept_multiple_files=True,
                    key="summary_upload",
                ) or []
                for uploaded_file in uploaded_files:
                    name = Path(uploaded_file.name).name
                    file_names.append(name)
                    total_size += uploaded_file.size
                    try:
                        documents.extend(load_uploaded_file(name, uploaded_file.getvalue()))
                    except ValueError as error:
                        st.warning(f"{name}: {error}")
            elif extension in {"pdf", "txt"}:
                data_dir = Path(__file__).resolve().parent / "data"
                existing_files = sorted(
                    (path for path in data_dir.iterdir()
                     if path.is_file() and path.suffix.lower() == f".{extension}"),
                    key=lambda path: path.name.casefold(),
                ) if data_dir.exists() else []
                if existing_files:
                    selected_paths = st.multiselect(
                        "Choose documents from data/", existing_files,
                        default=existing_files[:1],
                        format_func=lambda path: path.name, key="summary_project_files",
                    )
                    for selected_path in selected_paths:
                        file_names.append(selected_path.name)
                        total_size += selected_path.stat().st_size
                        documents.extend(load_file(selected_path))
                else:
                    st.info(f"No {extension.upper()} documents are available in data/.")
            else:
                st.caption("CSV files can be uploaded from your computer.")

        selected_name = ", ".join(file_names) if file_names else None
        if file_names:
            st.markdown(f"**Selected document(s):** {', '.join(f'`{name}`' for name in file_names)}")
            if document_type != "Webpage URL":
                st.caption(f"Total file size: {total_size:,} bytes")
        if documents:
            with st.expander("Document metadata"):
                st.json([document.metadata for document in documents])
            source_text = document_text(documents)
            if source_text:
                pages = {
                    (document.metadata.get("source"), document.metadata.get("page"))
                    for document in documents if document.metadata.get("page") is not None
                }
                page_label = f"{len(pages)} pages" if pages else f"{len(documents)} document section(s)"
                st.caption(f"Extracted {page_label} · {len(split_documents(documents))} content chunk(s)")
            else:
                st.warning("The selected document has no extractable text to summarise.")
        elif file_names and document_type != "Webpage URL":
            st.warning("No readable text was found in the selected document(s).")

        method = st.selectbox(
            "Choose Summarisation Method", ("Auto", "Stuff", "Map-Reduce"),
            format_func=lambda value: {
                "Auto": "Auto (Recommended)",
                "Stuff": "Stuff",
                "Map-Reduce": "Map-Reduce",
            }[value],
            key="summary_method",
        )
        is_valid_web_url = document_type == "Webpage URL" and bool(selected_name)
        can_summarise = bool(
            selected_name and (is_valid_web_url or (documents and document_text(documents)))
        )
        if st.button(
            "Summarise My Document", type="primary", use_container_width=True,
            disabled=not can_summarise,
        ):
            if not selected_model:
                st.error("Select an available model before summarising your document.")
            elif setting_error:
                st.error(setting_error)
            elif budget_error:
                st.error(budget_error)
            else:
                try:
                    if is_valid_web_url:
                        with st.spinner("Loading the webpage..."):
                            documents = load_webpage(selected_name)
                    source_text = document_text(documents)
                    context_budget = context_window_from_environment()
                    effective_method = select_summary_method(
                        source_text, method, context_window_tokens=context_budget
                    )
                    chunks = split_documents(documents)
                    estimated_input = estimate_input_tokens(source_text) + 128 * len(chunks)
                    if effective_method == "Map-Reduce":
                        estimated_input += 512 * len(chunks)
                        output_reserve = 1024 * len(chunks)
                    else:
                        output_reserve = 512
                    if can_request(estimated_input + output_reserve, remaining_tokens):
                        capture = UsageCaptureCallback()
                        model = get_cached_llm(PROVIDER_IDS[provider_name], selected_model)
                        with st.spinner("Reading your document and preparing a clear summary..."):
                            result = summarise_chain(
                                documents, llm=model, method=method,
                                context_window_tokens=context_budget,
                                config={"callbacks": [capture]},
                            )
                        st.session_state.last_document_summary = {
                            "name": selected_name, "method": result.method,
                            "summary": result.summary, "chunks": result.chunk_count,
                            "documents": result.document_count,
                        }
                        record_successful_request(
                            usage, capture, provider=PROVIDER_IDS[provider_name],
                            model=selected_model, mode="Summarise My Notes",
                            estimated_input=estimated_input, output_reserve=output_reserve,
                        )
                        st.session_state.studybuddy_usage = usage
                        st.rerun()
                except (ValueError, SummarizationError) as error:
                    st.error(str(error))
                except Exception as error:
                    show_provider_error(error, provider_name, selected_model)

        summary = st.session_state.get("last_document_summary")
        if summary and summary["name"] == selected_name:
            with st.container(border=True):
                st.markdown(f"### Summary: {summary['name']}")
                st.caption(
                    f"Method: {summary['method']} · Documents: {summary['documents']} · "
                    f"Source chunks: {summary['chunks']}"
                )
                st.markdown(summary["summary"])

with right:
    with st.container(border=True):
        section_header("Token Usage", "▤")
        st.caption(f"{usage['total_tokens']:,} used · {remaining_tokens:,} remaining")
        st.progress(min(1.0, usage["total_tokens"] / token_budget))
        metric_left, metric_right = st.columns(2)
        metric_left.metric("Tokens Used", f"{usage['total_tokens']:,}")
        metric_right.metric("Tokens Remaining", f"{remaining_tokens:,}")
        used_percent = usage["total_tokens"] / token_budget * 100
        st.markdown(
            f'<div class="sb-small-label">Total Token Budget: <strong>{token_budget:,}</strong>'
            f' &nbsp;·&nbsp; Usage: <strong>{used_percent:.2f}%</strong></div>',
            unsafe_allow_html=True,
        )
        if usage["estimated_requests"]:
            st.caption(
                f"{usage['actual_requests']} provider-reported request(s); "
                f"{usage['estimated_requests']} conservatively estimated request(s)."
            )
        elif usage["requests"]:
            st.caption("Token counts reported by the provider.")
        else:
            st.caption("Usage updates after each successful model request.")
        st.markdown(
            '<div class="sb-note">Session budget only. It does not represent provider account credits or API quota.</div>',
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        section_header("Quick Actions", "ϟ")
        st.button("▤  Explain a concept", use_container_width=True, on_click=set_mode, args=("Explain",))
        st.button("▱  Create flashcards", use_container_width=True, on_click=set_mode, args=("Flashcards",))
        st.button("◉  Continue chatting", use_container_width=True, on_click=set_mode, args=("Chat",))

    with st.container(border=True):
        section_header("Example Questions", "?")
        st.button(
            "Explain the difference between AI and ML.", use_container_width=True,
            on_click=queue_example, args=("Explain the difference between AI and Machine Learning.",),
        )
        st.button(
            "Create flashcards on Prompt Engineering.", use_container_width=True,
            on_click=queue_example, args=("Create flashcards on Prompt Engineering.",),
        )
        st.button(
            "What is an LLM and how does it work?", use_container_width=True,
            on_click=queue_example, args=("What is an LLM and how does it work?",),
        )

st.markdown(
    '<div style="text-align:center;color:#626262;font-size:.76rem;margin-top:.8rem">'
    'StudyBuddy AI v0.2 · Built with Python, LangChain &amp; Streamlit</div>',
    unsafe_allow_html=True,
)
