import gradio as gr
from detections_plate import plate_defect

with gr.Blocks() as demo:
    gr.Markdown("#  Plate Detection")
    gr.Markdown("## Detect vechile plate.")
    gr.Markdown("Upload an image of a glass product to detect any plate number.")

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="Upload glass image here!")
            predict_btn = gr.Button("DETECT!")       
        with gr.Column():
            output_image = gr.Image(type="pil", label="Detection result...")
            output_image_cropped = gr.Image(type="pil", label="Cropped Object")
            ocr_output = gr.Textbox(label="Nomor Pelat Terbaca (OCR)")
            status_box = gr.HTML(label="Status message")

    predict_btn.click(
        fn=plate_defect,
        inputs=input_image,
        outputs=[output_image, output_image_cropped, status_box, ocr_output]
    )

demo.launch()