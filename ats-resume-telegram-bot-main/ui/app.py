import os
import json
import gradio as gr
from PIL import Image

from app.services.parsing_service import parsing_service
from app.services.ats_service import ats_service
from app.services.llm_service import llm_service
from app.services.eval_service import eval_service
from app.services.ocr_service import ocr_service


def parse_document_ui(file):
    if file is None:
        return "Please upload a document file (PDF or Image).", "{}"
    res = parsing_service.parse_resume_file(file.name)
    raw_text = res.get("raw_text", "")
    json_str = json.dumps(res, indent=2)
    return raw_text, json_str


def score_ats_ui(resume_text, job_description):
    if not resume_text or not job_description:
        return 0.0, 0.0, [], [], []
    res = ats_service.evaluate(resume_text, job_description)
    return (
        res.get("ats_score", 0.0),
        res.get("semantic_similarity", 0.0),
        res.get("matched_skills", []),
        res.get("missing_skills", []),
        res.get("missing_projects", [])
    )


def vlm_qa_ui(image, question, resume_text):
    if image is None or not question:
        return "Please upload a document image and ask a question."
    res = llm_service.answer_question(Image.fromarray(image), question, resume_text=resume_text)
    return f"**Answer ({res.get('engine', 'VLM')}):**\n\n{res.get('answer', '')}\n\n*Latency:* {res.get('latency_ms', 0)} ms | *VRAM:* {res.get('memory_mb', 0)} MB"


def rewrite_resume_ui(resume_text, job_description):
    if not resume_text:
        return "Please enter candidate resume text."
    res = llm_service.rewrite_resume(resume_text, job_description)
    return f"{res.get('text', '')}\n\n---\n*Model:* {res.get('model', '')} | *Latency:* {res.get('latency_ms', 0)} ms"


def run_benchmark_ui():
    bench = eval_service.run_full_benchmark()
    return json.dumps(bench, indent=2)


with gr.Blocks(title="Multimodal Document Intelligence System", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🔬 Multimodal Document Intelligence & ATS Optimization System")
    gr.Markdown("### Research-Grade Deep Learning & Vision Language Model Pipeline for Document AI")

    with gr.Tabs():
        # TAB 1: OCR & PARSER
        with gr.TabItem("📄 Document OCR & LayoutLM Parser"):
            gr.Markdown("Upload scanned, photographed, or digital PDF resumes to parse with TrOCR, Donut, and LayoutLMv3.")
            with gr.Row():
                file_input = gr.File(label="Upload Resume Document (PDF / Image)")
                parse_btn = gr.Button("Extract & Parse Document", variant="primary")
            with gr.Row():
                raw_text_output = gr.Textbox(label="Extracted Document Text", lines=15)
                json_output = gr.Code(label="Structured JSON Schema (LayoutLMv3)", language="json", lines=15)

            parse_btn.click(parse_document_ui, inputs=[file_input], outputs=[raw_text_output, json_output])

        # TAB 2: SEMANTIC ATS SCORING
        with gr.TabItem("📊 Semantic ATS Engine & Skill Gap"):
            gr.Markdown("Dense Semantic Embedding Similarity Scoring (BGE-large / E5-large + FAISS).")
            with gr.Row():
                resume_text_in = gr.Textbox(label="Resume Text", lines=8)
                jd_text_in = gr.Textbox(label="Job Description Target", lines=8)
            score_btn = gr.Button("Calculate ATS Match Score", variant="primary")
            
            with gr.Row():
                ats_score_out = gr.Number(label="ATS Score (%)")
                sem_sim_out = gr.Number(label="Cosine Similarity")
            with gr.Row():
                matched_out = gr.JSON(label="Matched Skills")
                missing_out = gr.JSON(label="Missing Skills Matrix")
                proj_out = gr.JSON(label="Recommended Missing Projects")

            score_btn.click(
                score_ats_ui,
                inputs=[resume_text_in, jd_text_in],
                outputs=[ats_score_out, sem_sim_out, matched_out, missing_out, proj_out]
            )

        # TAB 3: VISUAL DOCUMENT QA
        with gr.TabItem("👁️ Multimodal Visual QA (VLM)"):
            gr.Markdown("Ask natural language questions directly on scanned resume images using Vision-Language Models (Qwen2-VL).")
            with gr.Row():
                vlm_img_in = gr.Image(label="Upload Scanned Resume Image")
                with gr.Column():
                    question_in = gr.Textbox(label="Ask Question", placeholder="What are my strongest machine learning skills?")
                    qa_resume_text = gr.Textbox(label="Optional Document Context Text", lines=4)
                    qa_btn = gr.Button("Run Visual QA", variant="primary")
            qa_ans_out = gr.Markdown(label="Model Response")

            qa_btn.click(vlm_qa_ui, inputs=[vlm_img_in, question_in, qa_resume_text], outputs=[qa_ans_out])

        # TAB 4: QLORA RESUME REWRITER
        with gr.TabItem("🤖 Fine-Tuned QLoRA LLM Rewriter"):
            gr.Markdown("Local fine-tuned LLM (Qwen2.5 / Llama-3) for ATS resume transformation.")
            with gr.Row():
                rew_resume_in = gr.Textbox(label="Candidate Resume Text", lines=8)
                rew_jd_in = gr.Textbox(label="Target Job Description", lines=8)
            rew_btn = gr.Button("Generate ATS Optimized Resume", variant="primary")
            rew_out = gr.Markdown(label="Optimized Output")

            rew_btn.click(rewrite_resume_ui, inputs=[rew_resume_in, rew_jd_in], outputs=[rew_out])

        # TAB 5: BENCHMARK & EVALUATION
        with gr.TabItem("⚡ Model Benchmark & Evaluation"):
            gr.Markdown("Empirical Model Comparison Suite (TrOCR vs Donut, BGE vs E5, Accuracy, Latency & VRAM).")
            bench_btn = gr.Button("Run Model Comparison Benchmark", variant="primary")
            bench_out = gr.Code(label="Benchmark Results JSON", language="json", lines=20)

            bench_btn.click(run_benchmark_ui, outputs=[bench_out])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
