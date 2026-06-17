
import streamlit as st
import pandas as pd
import json
import re
import os
from datetime import datetime

# Optional imports are handled safely
try:
    from openai import OpenAI
except Exception:
    OpenAI = None

try:
    import ollama
except Exception:
    ollama = None


st.set_page_config(
    page_title="LLM Creative Problem Solver",
    page_icon="🤖",
    layout="wide"
)

# ======================================================
# LLM CREATIVE PROBLEM SOLVER
# Goal -> Reverse Thinking -> LLM Ideas -> Math Scoring
# ======================================================

DEFAULT_SYSTEM_PROMPT = """
You are an expert in Creative Problem Solving, Reverse Thinking, Design Thinking, Innovation Management, and educational technology.

Your task is to analyze a problem and generate structured solution ideas.

You must return ONLY valid JSON.
Do not include markdown.
Do not include explanations outside JSON.

JSON schema:
{
  "problem_reframe": "...",
  "anti_goal": "...",
  "root_causes": [
    {
      "cause": "...",
      "explanation": "..."
    }
  ],
  "methods": [
    {
      "method_name": "...",
      "why_suitable": "...",
      "steps": ["...", "...", "..."]
    }
  ],
  "solution_ideas": [
    {
      "idea_name": "...",
      "description": "...",
      "method_used": "...",
      "implementation_steps": ["...", "...", "..."],
      "expected_output": "...",
      "impact": 1,
      "feasibility": 1,
      "novelty": 1,
      "cost": 1,
      "risk": 1,
      "time": 1
    }
  ],
  "final_recommendation": {
    "summary": "...",
    "first_action": "...",
    "success_metrics": ["...", "...", "..."]
  }
}

Scoring rules:
- impact, feasibility, novelty, cost, risk, time must be integers from 1 to 5.
- For cost, risk, and time: 1 means low/better, 5 means high/worse.
- Generate practical, ethical, safe, and realistic ideas.
"""

VIETNAMESE_PROMPT_NOTE = """
Hãy trả lời bằng tiếng Việt trong tất cả các trường text của JSON.
"""


# -----------------------------
# Utility functions
# -----------------------------

def extract_json(text):
    """Extract JSON object from LLM output."""
    if not text:
        raise ValueError("Empty LLM response")

    text = text.strip()

    # Remove code fences if any
    text = re.sub(r"^```json", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^```", "", text).strip()
    text = re.sub(r"```$", "", text).strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    # Find first {...} block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return json.loads(match.group(0))

    raise ValueError("Could not parse JSON from LLM response")


def build_user_prompt(problem, area, audience, constraints, num_ideas):
    return f"""
Problem / Goal:
{problem}

Area:
{area}

Target users / audience:
{audience}

Constraints:
{constraints}

Number of solution ideas required:
{num_ideas}

Please use this thinking process:
1. Reframe the problem clearly.
2. Create an anti-goal using reverse thinking.
3. Identify root causes and failure factors.
4. Recommend suitable problem-solving methods.
5. Generate solution ideas.
6. Score each idea using impact, feasibility, novelty, cost, risk, and time.
7. Give a final recommendation.
"""


def call_openai_llm(api_key, model, system_prompt, user_prompt, temperature):
    if OpenAI is None:
        raise RuntimeError("OpenAI package is not installed. Please run: pip install openai")

    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=temperature
    )

    return response.choices[0].message.content


def call_ollama_llm(model, system_prompt, user_prompt, temperature):
    if ollama is None:
        raise RuntimeError("Ollama package is not installed. Please run: pip install ollama")

    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        options={"temperature": temperature}
    )

    return response["message"]["content"]


def fallback_json(problem, area, num_ideas):
    """Offline fallback if LLM is unavailable."""
    ideas = []
    base_ideas = [
        ("Khảo sát người dùng", "Tạo biểu mẫu khảo sát để hiểu đúng nhu cầu và nguyên nhân gốc rễ.", "Design Thinking"),
        ("Tạo bản thử nghiệm MVP", "Xây dựng phiên bản đơn giản nhất để kiểm tra ý tưởng nhanh.", "MVP"),
        ("Dùng tư duy ngược", "Liệt kê cách làm vấn đề tệ hơn, sau đó đảo ngược thành hành động tích cực.", "Reverse Thinking"),
        ("Tổ chức workshop nhóm", "Cho nhóm thảo luận, phản biện và chọn giải pháp khả thi.", "Creative Problem Solving"),
        ("Dùng AI hỗ trợ", "Dùng LLM để gợi ý phương pháp, tạo ý tưởng, viết kế hoạch và đánh giá.", "AI-Assisted Problem Solving"),
        ("Đo lường bằng dữ liệu", "Xác định chỉ số đo hiệu quả trước và sau khi triển khai.", "Data-Driven Decision Making")
    ]

    for i, item in enumerate(base_ideas[:num_ideas], 1):
        ideas.append({
            "idea_name": item[0],
            "description": item[1],
            "method_used": item[2],
            "implementation_steps": [
                "Xác định phạm vi nhỏ để thử nghiệm",
                "Thực hiện bản mẫu hoặc hoạt động mẫu",
                "Thu thập phản hồi và cải tiến"
            ],
            "expected_output": "Kế hoạch hành động hoặc prototype có thể kiểm tra được",
            "impact": 4,
            "feasibility": 4,
            "novelty": 3,
            "cost": 2,
            "risk": 2,
            "time": 2
        })

    return {
        "problem_reframe": f"Vấn đề cần giải quyết là: {problem}",
        "anti_goal": f"Làm thế nào để vấn đề này trở nên tệ hơn hoặc giải pháp thất bại: {problem}?",
        "root_causes": [
            {"cause": "Chưa hiểu rõ người dùng", "explanation": "Giải pháp có thể sai nếu không nắm đúng nhu cầu thật."},
            {"cause": "Thiếu thử nghiệm nhỏ", "explanation": "Triển khai lớn ngay có thể gây lãng phí thời gian và chi phí."},
            {"cause": "Thiếu tiêu chí đánh giá", "explanation": "Không biết giải pháp có hiệu quả hay không nếu không có chỉ số đo."}
        ],
        "methods": [
            {
                "method_name": "Design Thinking",
                "why_suitable": "Giúp bắt đầu từ nhu cầu người dùng và kiểm tra giải pháp bằng bản mẫu.",
                "steps": ["Empathize", "Define", "Ideate", "Prototype", "Test"]
            },
            {
                "method_name": "Reverse Thinking",
                "why_suitable": "Giúp phát hiện nguyên nhân thất bại và rủi ro dễ bị bỏ sót.",
                "steps": ["Đặt mục tiêu", "Đặt câu hỏi ngược", "Liệt kê thất bại", "Đảo ngược thành giải pháp"]
            }
        ],
        "solution_ideas": ideas,
        "final_recommendation": {
            "summary": "Nên bắt đầu bằng khảo sát người dùng, tạo MVP và đo lường kết quả bằng chỉ số rõ ràng.",
            "first_action": "Tạo bảng khảo sát ngắn và chọn một nhóm nhỏ để thử nghiệm.",
            "success_metrics": ["Mức hài lòng", "Tỷ lệ hoàn thành nhiệm vụ", "Số phản hồi tích cực"]
        }
    }


def priority_score(row, weights):
    """
    Mathematical model:
    S_i = 100 * [
        wI*(I/5) + wF*(F/5) + wN*(N/5)
        + wC*(1-C/5) + wR*(1-R/5) + wT*(1-T/5)
    ] / sum(w)
    """
    I = row["impact"] / 5
    F = row["feasibility"] / 5
    N = row["novelty"] / 5
    C = 1 - row["cost"] / 5
    R = 1 - row["risk"] / 5
    T = 1 - row["time"] / 5

    numerator = (
        weights["impact"] * I +
        weights["feasibility"] * F +
        weights["novelty"] * N +
        weights["cost"] * C +
        weights["risk"] * R +
        weights["time"] * T
    )

    return round(100 * numerator / sum(weights.values()), 2)


def safe_int(x, default=3):
    try:
        x = int(x)
        return max(1, min(5, x))
    except Exception:
        return default


def make_ideas_dataframe(data, weights):
    rows = []
    for idx, idea in enumerate(data.get("solution_ideas", []), 1):
        row = {
            "No": idx,
            "Idea name": idea.get("idea_name", ""),
            "Description": idea.get("description", ""),
            "Method": idea.get("method_used", ""),
            "Expected output": idea.get("expected_output", ""),
            "impact": safe_int(idea.get("impact", 3)),
            "feasibility": safe_int(idea.get("feasibility", 3)),
            "novelty": safe_int(idea.get("novelty", 3)),
            "cost": safe_int(idea.get("cost", 3)),
            "risk": safe_int(idea.get("risk", 3)),
            "time": safe_int(idea.get("time", 3)),
            "Implementation steps": " | ".join(idea.get("implementation_steps", []))
        }
        row["Priority score"] = priority_score(row, weights)
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    return df.sort_values("Priority score", ascending=False).reset_index(drop=True)


def create_report(problem, area, data, df, weights):
    report = []
    report.append("LLM CREATIVE PROBLEM SOLVER REPORT")
    report.append(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    report.append(f"Problem: {problem}")
    report.append(f"Area: {area}")
    report.append("")
    report.append("1. Problem reframe")
    report.append(data.get("problem_reframe", ""))
    report.append("")
    report.append("2. Anti-goal")
    report.append(data.get("anti_goal", ""))
    report.append("")
    report.append("3. Root causes")
    for c in data.get("root_causes", []):
        report.append(f"- {c.get('cause','')}: {c.get('explanation','')}")
    report.append("")
    report.append("4. Recommended methods")
    for m in data.get("methods", []):
        report.append(f"- {m.get('method_name','')}: {m.get('why_suitable','')}")
        steps = m.get("steps", [])
        if steps:
            report.append("  Steps: " + " -> ".join(steps))
    report.append("")
    report.append("5. Mathematical scoring model")
    report.append("S_i = 100 * [wI*(I/5) + wF*(F/5) + wN*(N/5) + wC*(1-C/5) + wR*(1-R/5) + wT*(1-T/5)] / sum(w)")
    report.append(f"Weights: {weights}")
    report.append("")
    report.append("6. Ranked solution ideas")
    if not df.empty:
        for _, row in df.iterrows():
            report.append(f"- {row['Idea name']} | Score: {row['Priority score']}/100")
            report.append(f"  Method: {row['Method']}")
            report.append(f"  Description: {row['Description']}")
            report.append(f"  Steps: {row['Implementation steps']}")
    report.append("")
    report.append("7. Final recommendation")
    fr = data.get("final_recommendation", {})
    report.append(fr.get("summary", ""))
    report.append(f"First action: {fr.get('first_action', '')}")
    report.append("Success metrics: " + ", ".join(fr.get("success_metrics", [])))

    return "\n".join(report)


# -----------------------------
# UI
# -----------------------------

st.title("🤖 LLM Creative Problem Solver")
st.caption("Dùng mô hình AI LLM để tạo ý tưởng, phương pháp và kế hoạch giải quyết vấn đề")

st.markdown("""
### Quy trình AI

**User Problem → LLM Analysis → Reverse Thinking → Problem-Solving Methods → Solution Ideas → Mathematical Ranking → Final Plan**

Phần mềm hỗ trợ:
- **OpenAI API**: dùng model LLM qua API.
- **Ollama Local**: dùng LLM chạy trên máy tính, ví dụ `llama3.2`, `mistral`, `qwen`, `gemma`.
- **Fallback Offline**: nếu chưa có API/LLM local thì vẫn tạo kết quả mẫu.
""")

with st.expander("📘 Mô hình toán học"):
    st.latex(r"""
    S_i = 100 \times
    \frac{
    w_I\frac{I_i}{5}
    + w_F\frac{F_i}{5}
    + w_N\frac{N_i}{5}
    + w_C(1-\frac{C_i}{5})
    + w_R(1-\frac{R_i}{5})
    + w_T(1-\frac{T_i}{5})
    }
    {w_I+w_F+w_N+w_C+w_R+w_T}
    """)
    st.markdown("""
Ý nghĩa:
- Impact, Feasibility, Novelty càng cao càng tốt.
- Cost, Risk, Time càng thấp càng tốt.
- Người dùng có thể chỉnh trọng số để ưu tiên theo mục tiêu thực tế.
""")

st.divider()

with st.sidebar:
    st.header("⚙️ Cấu hình LLM")

    llm_provider = st.selectbox(
        "Chọn mô hình AI",
        ["OpenAI API", "Ollama Local", "Fallback Offline"]
    )

    temperature = st.slider("Temperature", 0.0, 1.5, 0.7, 0.1)

    if llm_provider == "OpenAI API":
        openai_key_input = st.text_input(
            "OpenAI API Key",
            type="password",
            placeholder="sk-..."
        )
        openai_model = st.text_input("OpenAI model", value="gpt-4o-mini")
        st.caption("Khuyến nghị: không lưu API key trực tiếp trong code.")
    elif llm_provider == "Ollama Local":
        ollama_model = st.text_input("Ollama model", value="llama3.2")
        st.caption("Ví dụ: llama3.2, mistral, qwen2.5, gemma2")
    else:
        st.info("Chế độ này không cần Internet hoặc API.")

    st.header("⚖️ Trọng số")
    w_impact = st.slider("Impact", 1, 5, 5)
    w_feasibility = st.slider("Feasibility", 1, 5, 4)
    w_novelty = st.slider("Novelty", 1, 5, 3)
    w_cost = st.slider("Low Cost", 1, 5, 3)
    w_risk = st.slider("Low Risk", 1, 5, 4)
    w_time = st.slider("Fast Time", 1, 5, 3)

weights = {
    "impact": w_impact,
    "feasibility": w_feasibility,
    "novelty": w_novelty,
    "cost": w_cost,
    "risk": w_risk,
    "time": w_time
}

col1, col2 = st.columns([2, 1])

with col1:
    problem = st.text_area(
        "🎯 Nhập vấn đề hoặc mục tiêu",
        placeholder="Ví dụ: Làm sao để sinh viên học lập trình Python hiệu quả hơn?",
        height=130
    )

    constraints = st.text_area(
        "📌 Ràng buộc / điều kiện",
        placeholder="Ví dụ: chi phí thấp, dễ triển khai trong lớp học, phù hợp sinh viên năm nhất...",
        height=100
    )

with col2:
    area = st.selectbox(
        "Lĩnh vực",
        [
            "Giáo dục",
            "Công nghệ / Phần mềm / AI",
            "Kinh doanh",
            "Quản lý dự án",
            "Đời sống / Xã hội",
            "Khác"
        ]
    )

    audience = st.text_input(
        "Đối tượng sử dụng",
        value="Sinh viên / người học"
    )

    num_ideas = st.slider("Số ý tưởng cần tạo", 3, 10, 5)

st.divider()

if st.button("🚀 Dùng LLM để tạo và giải quyết vấn đề", use_container_width=True):
    if not problem.strip():
        st.warning("Vui lòng nhập vấn đề hoặc mục tiêu.")
    else:
        system_prompt = DEFAULT_SYSTEM_PROMPT + "\n" + VIETNAMESE_PROMPT_NOTE
        user_prompt = build_user_prompt(problem, area, audience, constraints, num_ideas)

        raw_output = ""
        data = None
        used_mode = llm_provider

        try:
            with st.spinner("AI LLM đang phân tích vấn đề và tạo giải pháp..."):
                if llm_provider == "OpenAI API":
                    api_key = openai_key_input or os.getenv("OPENAI_API_KEY")
                    if not api_key:
                        raise RuntimeError("Chưa nhập OpenAI API key hoặc chưa thiết lập biến môi trường OPENAI_API_KEY.")
                    raw_output = call_openai_llm(api_key, openai_model, system_prompt, user_prompt, temperature)

                elif llm_provider == "Ollama Local":
                    raw_output = call_ollama_llm(ollama_model, system_prompt, user_prompt, temperature)

                else:
                    data = fallback_json(problem, area, num_ideas)

                if data is None:
                    data = extract_json(raw_output)

        except Exception as e:
            st.error(f"LLM gặp lỗi: {e}")
            st.info("Phần mềm sẽ dùng chế độ Fallback Offline để vẫn tạo kết quả.")
            used_mode = "Fallback Offline"
            data = fallback_json(problem, area, num_ideas)

        df = make_ideas_dataframe(data, weights)

        st.success(f"Đã hoàn thành phân tích bằng chế độ: {used_mode}")

        st.header("1. Vấn đề được diễn giải lại")
        st.info(data.get("problem_reframe", ""))

        st.header("2. Câu hỏi tư duy ngược")
        st.warning(data.get("anti_goal", ""))

        st.header("3. Nguyên nhân gốc rễ / yếu tố gây thất bại")
        root_causes = data.get("root_causes", [])
        if root_causes:
            root_df = pd.DataFrame(root_causes)
            st.dataframe(root_df, use_container_width=True)

        st.header("4. Phương pháp giải quyết vấn đề do LLM đề xuất")
        methods = data.get("methods", [])
        if methods:
            method_rows = []
            for m in methods:
                method_rows.append({
                    "Method": m.get("method_name", ""),
                    "Why suitable": m.get("why_suitable", ""),
                    "Steps": " → ".join(m.get("steps", []))
                })
            st.dataframe(pd.DataFrame(method_rows), use_container_width=True)

        st.header("5. Ý tưởng giải pháp và điểm ưu tiên")
        if not df.empty:
            st.dataframe(df, use_container_width=True)

            st.subheader("Biểu đồ xếp hạng giải pháp")
            chart_df = df[["Idea name", "Priority score"]].set_index("Idea name")
            st.bar_chart(chart_df)

            best = df.iloc[0]
            st.subheader("🏆 Giải pháp được ưu tiên cao nhất")
            st.markdown(f"""
**{best['Idea name']}**

**Điểm ưu tiên:** {best['Priority score']}/100

**Phương pháp:** {best['Method']}

**Mô tả:** {best['Description']}

**Các bước triển khai:** {best['Implementation steps']}
""")
        else:
            st.warning("Không tạo được bảng ý tưởng.")

        st.header("6. Khuyến nghị cuối cùng")
        fr = data.get("final_recommendation", {})
        st.markdown(f"""
**Tóm tắt:** {fr.get("summary", "")}

**Hành động đầu tiên:** {fr.get("first_action", "")}

**Chỉ số đánh giá thành công:** {", ".join(fr.get("success_metrics", []))}
""")

        st.header("7. Xuất kết quả")

        report = create_report(problem, area, data, df, weights)

        if not df.empty:
            st.download_button(
                "📥 Tải bảng ý tưởng CSV",
                data=df.to_csv(index=False).encode("utf-8-sig"),
                file_name="llm_solution_ideas.csv",
                mime="text/csv"
            )

        st.download_button(
            "📄 Tải báo cáo TXT",
            data=report.encode("utf-8"),
            file_name="llm_problem_solver_report.txt",
            mime="text/plain"
        )

        st.download_button(
            "🧾 Tải JSON từ LLM",
            data=json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="llm_output.json",
            mime="application/json"
        )

        with st.expander("Xem raw output từ LLM"):
            st.text(raw_output if raw_output else json.dumps(data, ensure_ascii=False, indent=2))

else:
    st.info("Nhập vấn đề, chọn mô hình AI, sau đó bấm nút để LLM phân tích và đề xuất giải pháp.")
