from google import genai
import pandas as pd
import gradio as gr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

# 0. Gemini 키 환경변수에서 읽기
# Hugging Face Spaces에서는 Settings → Variables에 GEMINI_API_KEY 넣어두면 됨
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY 환경변수가 설정되지 않았습니다.")
client = genai.Client(api_key=api_key)

# === 여기부터는 방금 '이 코드로 갈게' 했던 그 코드 그대로 복붙 ===
EXCEL_PATH = "heebot 학습자료.xlsx"  # 같은 폴더에 업로드했다고 가정

df_raw = pd.read_excel(EXCEL_PATH).fillna("")
print("엑셀 컬럼:", df_raw.columns.tolist())

def find_col(possible_names):
    for col in df_raw.columns:
        for name in possible_names:
            if name in str(col):
                return col
    return None

col_problem  = find_col(["문제 내용", "문제내용", "problem"])
col_solution = find_col(["해결 방안", "해결방안", "solution"])
col_industry = find_col(["업종", "industry"])
col_category = find_col(["카테고리", "문제유형", "category"])

missing = [n for n,c in [
    ("문제 내용", col_problem),
    ("해결 방안", col_solution),
    ("업종", col_industry),
    ("카테고리", col_category),
] if c is None]

if missing:
    raise ValueError(
        f"엑셀에서 다음 컬럼 이름을 찾지 못했어요: {missing}\n"
        f"현재 컬럼들: {df_raw.columns.tolist()}"
    )

df = pd.DataFrame({
    "problem":  df_raw[col_problem].astype(str),
    "solution": df_raw[col_solution].astype(str),
    "industry": df_raw[col_industry].astype(str),
    "category": df_raw[col_category].astype(str),
})

vectorizer = TfidfVectorizer()
kb_tfidf = vectorizer.fit_transform(df["problem"].tolist())

def is_smalltalk(text: str) -> bool:
    t = text.strip().lower()
    if not t:
        return False
    greetings = ["안녕", "안녕하세요", "ㅎㅇ", "하이", "hi", "hello"]
    thanks = ["고마워", "감사", "수고", "또 올게", "잘가", "see you"]
    if any(g == t or g in t for g in greetings) and len(t) <= 10:
        return True
    if any(k in t for k in thanks):
        return True
    return False

def retrieve_best_row(user_text: str, industry: str, issue_type: str, top_k:int = 3):
    if df.empty:
        return df.iloc[[]]
    full_query = f"{user_text} {industry} {issue_type}"
    q_vec = vectorizer.transform([full_query])
    sims = cosine_similarity(q_vec, kb_tfidf)[0]
    idx_sorted = sims.argsort()[::-1]
    candidates = []
    for idx in idx_sorted[:top_k*5]:
        score = sims[idx]
        if score <= 0:
            continue
        row = df.iloc[idx]
        candidates.append((idx, score, row))
    if not candidates:
        return df.iloc[[]]
    both = [
        (i,s,r) for (i,s,r) in candidates
        if (industry in r["industry"]) and (issue_type in r["category"])
    ]
    if both:
        both.sort(key=lambda x: x[1], reverse=True)
        best_idx = [i for (i,_,_) in both[:top_k]]
        return df.iloc[best_idx]
    either = [
        (i,s,r) for (i,s,r) in candidates
        if (industry in r["industry"]) or (issue_type in r["category"])
    ]
    if either:
        either.sort(key=lambda x: x[1], reverse=True)
        best_idx = [i for (i,_,_) in either[:top_k]]
        return df.iloc[best_idx]
    candidates.sort(key=lambda x: x[1], reverse=True)
    best_idx = [i for (i,_,_) in candidates[:top_k]]
    return df.iloc[best_idx]

def heebot_reply(user_text: str, industry: str, issue_type: str) -> str:
    rows = retrieve_best_row(user_text, industry, issue_type, top_k=3)
    if not rows.empty:
        kb_lines = []
        for _, r in rows.iterrows():
            kb_lines.append(
                f"- [업종] {r['industry']} / [카테고리] {r['category']}\n"
                f"  · 문제 내용: {r['problem']}\n"
                f"  · 해결 방안: {r['solution']}"
            )
        kb_context = "\n".join(kb_lines)
        prompt = f"""
[선택된 업종]
{industry}

[선택된 문제 유형]
{issue_type}

[사장님의 고민]
{user_text}

[과거 컨설팅 사례 (Knowledge Base에서 검색한 결과)]
{kb_context}

[작성 지시]
- 위 컨설팅 사례들을 '참고용 자료'로 보고,
- 현재 사장님의 고민에 맞게 내용을 재구성해서 대답해줘.
- 말투는 실제 컨설턴트처럼 공손하지만 너무 딱딱하지 않게.
- 3~5단계 실행 플랜 형식으로 써줘.
- 가능하면 업종({industry})과 문제 유형({issue_type})에 맞는 구체적인 팁을 넣어줘.
"""
        try:
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            text = (resp.text or "").strip()
            if not text:
                text = "LLM에서 빈 응답이 돌아왔어요. 질문을 조금 바꿔서 다시 시도해 주세요."
            return "📌 (Knowledge Base 기반 + LLM 정리)\n" + text
        except Exception as e:
            first_sol = rows.iloc[0]["solution"]
            return f"📌 (Knowledge Base 원문)\n{first_sol}\n\n⚠️ LLM 호출 오류: {e}"
    try:
        prompt = (
            f"업종: {industry}\n"
            f"문제 유형: {issue_type}\n"
            f"사장님의 고민: {user_text}\n\n"
            "위 정보를 참고해서, 소상공인 컨설턴트처럼 한국어로 구체적인 해결 전략을 3~5단계로 제안해줘."
        )
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        text = (resp.text or "").strip()
        if not text:
            text = "LLM에서 빈 응답이 돌아왔어요. 질문을 조금 바꿔서 다시 시도해 주세요."
        return "🤖 (LLM 보완 – KB 유사 사례 없음)\n" + text
    except Exception as e:
        return f"🤖 (LLM 호출 오류)\n{e}"

custom_css = """
body {background-color: #FAFAF7;}
.gradio-container {max-width: 760px !important; margin: auto;}
.gr-chatbot {background-color: white !important; border-radius: 20px; box-shadow: 0 4px 15px rgba(0,0,0,0.08);}
.user.svelte-1lcyr3f {
    background-color: #CFE5CF !important;
    color: #000 !important;
    border-radius: 16px 16px 0px 16px !important;
}
.bot.svelte-1lcyr3f {
    background-color: #F3F6F2 !important;
    color: #333 !important;
    border-radius: 16px 16px 16px 0px !important;
}
"""

industries = ["한식", "중식", "서양식", "일식", "분식", "간이음식"]
issue_types = ["맛","만족도","음식량","서비스","메뉴","가격","분위기",
               "청결도","위치","목적","대기시간","배달","주차"]

initial_msg = (
    "안녕하세요, 희봇입니다 😊\n\n"
    "먼저 위에서 **업종**과 **문제 유형**을 선택해 주세요.\n"
    "그 다음 아래처럼 고민을 적어주시면, 학습자료 + Gemini를 활용해서 전략을 정리해 드릴게요.\n\n"
    "예시 질문:\n"
    "- \"점심 시간 손님이 예전보다 많이 줄었어요. 한식에 학생 손님이 많은데 뭐가 문제일까요?\"\n"
    "- \"리뷰는 많은데 재방문이 잘 안 되는 것 같아요. 단골을 어떻게 늘릴 수 있을까요?\"\n"
    "- \"가격 인상을 해야 할 것 같은데, 손님 이탈을 최소화하는 방법이 있을까요?\""
)

with gr.Blocks(css=custom_css, theme=gr.themes.Soft(primary_hue="green")) as demo:
    gr.HTML("""
    <div style="text-align:center; font-family:'Pretendard',sans-serif; padding:15px;">
        <h1 style="color:#2E7D32; font-weight:900;">🍽️ 희봇 HeeBot</h1>
        <p style="color:#555;">heebot 학습자료.xlsx 기반 KB 우선 답변 + Gemini 보완</p>
        <hr style="border:0; border-top:2px solid #DCE7DC; width:60%; margin:auto;">
    </div>
    """)

    with gr.Row():
        industry_dd = gr.Dropdown(industries, label="업종", value="한식")
        issue_dd = gr.Dropdown(issue_types, label="문제 유형", value="맛")

    chatbot = gr.Chatbot(
        height=460,
        show_label=False,
        bubble_full_width=False,
        value=[(None, initial_msg)],
    )
    msg = gr.Textbox(label="메시지 입력", placeholder="예: 점심 손님이 줄었어요...")

    send_btn = gr.Button("📨 전송", variant="primary")

    def respond(user, chat_history, industry, issue_type):
        if not user.strip():
            return "", chat_history
        if is_smalltalk(user):
            reply = "안녕하세요 사장님 😊\n가게 운영이나 매출·리뷰·단골·홍보 관련해서 편하게 말씀해 주세요."
        else:
            reply = heebot_reply(user, industry, issue_type)
        chat_history = chat_history + [(user, reply)]
        return "", chat_history

    msg.submit(respond, [msg, chatbot, industry_dd, issue_dd], [msg, chatbot])
    send_btn.click(respond, [msg, chatbot, industry_dd, issue_dd], [msg, chatbot])

# HF Spaces에서 자동으로 이 demo가 실행됨
if __name__ == "__main__":
    demo.launch()
