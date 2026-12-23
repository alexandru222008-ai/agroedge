# References, attribution, and AI assistance disclosure

Last updated: 2026-12-23

## Dataset
- Name / publisher: PlantVillage, hosted as `mohanty/PlantVillage` on Hugging Face.
- URL: https://huggingface.co/datasets/mohanty/PlantVillage
- License shown on the dataset card: CC BY-SA 3.0. Verify the current dataset revision, license, attribution, and share-alike obligations before submission or redistribution.
- Revision and access date: Preliminary run: revision 9e97599868962bd0079b8db4b7f1efa9185fa1e7, 22 December 2026, as recorded in PRELIMINARY_RESULTS.md.
- Required scholarly citation: Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science*, 7, 1419. https://doi.org/10.3389/fpls.2016.01419
- Classes and image counts: 38 classes; 1,824 training, 456 validation, 608 held-out test images in the preliminary run.

## Architecture papers
- Howard et al. (2019), Searching for MobileNetV3. https://arxiv.org/abs/1905.02244
- He et al. (2016), Deep Residual Learning for Image Recognition. https://doi.org/10.1109/CVPR.2016.90
- Tan and Le (2019), EfficientNet. https://arxiv.org/abs/1905.11946

## Software documentation
- PyTorch: https://pytorch.org/docs/stable/index.html
- torchvision: https://pytorch.org/vision/stable/models.html
- Streamlit: https://docs.streamlit.io/
- scikit-learn: https://scikit-learn.org/stable/modules/model_evaluation.html
- ONNX: https://onnx.ai/onnx/
- ONNX Runtime quantization: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
- Hugging Face Datasets: https://huggingface.co/docs/datasets/

## AI assistance disclosure
Generative AI assistance was used in the development of this repository. On 2026-12-22, ChatGPT (OpenAI) was used to review the project against the supplied evaluation feedback, identify implementation gaps, draft and revise Python code and documentation, and prepare repository changes. AI assistance included edits to the training augmentation pipeline, benchmark and comparison code, ONNX Runtime static INT8 quantization pipeline, Streamlit interface, notebook cells, and economic calculation tests.

The student remains responsible for understanding, checking, running, and defending every part of the project. The code changes have not yet been independently executed end-to-end in Google Colab or verified on the student's target hardware. Three preliminary model training and held-out evaluation runs are recorded in PRELIMINARY_RESULTS.md. Full-data training, static INT8, field experiments, local invoice survey and measured ROI are not completed. The student must review the changes, run the tests and experiments, record actual outputs, and correct any errors before submission.

Do not describe AI-generated code or text as personally authored without disclosure. Keep a dated record of additional AI tools, prompts/tasks, edits, and the student's own verification. Follow the competition's current AI-use policy and any supervisor instructions.

## 23 December 2026 AI-assisted revision
ChatGPT assisted in calculating bootstrap intervals from recorded confusion matrices, creating plots and preliminary competition documents, revising the economic calculator with published Moldova sources, adding demo images and refining benchmark code. See [ROI_METHOD.md](ROI_METHOD.md) for local economic sources and [demo attribution](../demo/README.md). The student is responsible for independent review, discussion and oral defense. No new GPU training or static INT8 run occurred.


## 23 December 2026 — Full-run initiation and paper
ChatGPT assisted beginning the full-data Colab notebook in a T4 runtime, drafting the stand-folder research paper, and implementing verification and regeneration of final deliverables using measured run artifacts. The GPU session successfully prepared the full dataset and began training. Completion and real H1/benchmark results were not yet observed at the time of this entry. The document renderer was exercised with isolated synthetic fixture data only; those fixtures are not experimental results. Student review and independent defense remain required.
