# References (IEEE style, draft)

Rules used: details come only from local files (the PDFs in `499B/papers/`, repository docs, and package metadata in
the project's virtual environment). Where a year, venue or author list could not be confirmed from a local file, the
entry gives the title and is marked **[check]**. No citation was guessed. Complete every [check] entry from the
publisher's page before submission. Cite in order of first appearance in the final report and renumber.

## A. Papers in the project's papers folder (details read from the PDFs)

[1] A. Majumder, J. Mallick, D. Das, A. Chowdhury and S. Debi, "Advancing traffic safety in dense urban settings: A robust real-time wrong-way driving detection system with Hough transform and YOLOv5," *IET Image Processing*, 2026, doi: 10.1049/ipr2.70322. [check volume and article number; received 21 Jul 2025, accepted 19 Feb 2026]

[2] M. Özkul and I. Çapuni, "Police-less multi-party traffic violation detection and reporting system with privacy preservation," *IET Intelligent Transport Systems*, vol. 12, no. 5, pp. 351-358, 2018, doi: 10.1049/iet-its.2017.0122.

[3] M. L. Ali, H. Ullah, et al., "Real-time object detection for unmanned vehicles in Bangladesh: Dataset, implementation and evaluation," *The Journal of Engineering*, 2024, doi: 10.1049/tje2.70033. [check full author list, volume and article number]

[4] D. Rawat, K. Gupta, A. Basu Roy and R. K. Sarvadevabhatla, "DashCop: Automated e-ticket generation for two-wheeler traffic violations using dashcam videos," in *Proc. IEEE/CVF Winter Conf. Applications of Computer Vision (WACV)*, 2025. [check pages]

[5] S. Charran R and R. K. Dubey, "Edge-AI perception node for cooperative road-safety enforcement and connected-vehicle integration," arXiv:2601.07845 [cs.CV], Jan. 2026.

[6] A. Abdelhalim, "Data enforced: An exploratory impact analysis of automated speed enforcement in the District of Columbia," arXiv:2106.09933 [cs.CY], 2021; accepted at the 24th IEEE Intelligent Transportation Systems Conf. (ITSC), 2021. [check final proceedings details]

[7] A. Holla B., M. M. Pai, U. Verma and R. M. Pai, "Vehicle re-identification and tracking: Algorithmic approach, challenges and future directions," *IEEE Open J. Intelligent Transportation Systems*, vol. 6, 2025, doi: 10.1109/OJITS.2025.3538037. [check pages]

[8] M. C. Rademeyer, A. Barnard and M. J. Booysen, "Optoelectronic and environmental factors affecting the accuracy of crowd-sourced vehicle-mounted license plate recognition," *IEEE Open J. Intelligent Transportation Systems*, vol. 1, 2020, doi: 10.1109/OJITS.2020.2991402. [check pages]

[9] H. Wang, H. Chen, Q. Wu, C. Ma and Y. Li, "Multi-intersection traffic optimisation: A benchmark dataset and a strong baseline," *IEEE Open J. Intelligent Transportation Systems*, vol. 3, 2022, doi: 10.1109/OJITS.2021.3126126. [check pages]

## B. Plate data and models (from `models/README.md` and `docs/OCR_V5.md`)

[10] M. T. Hasan and S. M. M. Ahsan, "NightLPBD: A YOLO-based single-stage framework for nighttime license plate recognition," in *IEEE COMPAS*, 2025, doi: 10.1109/COMPAS67506.2025.11381609. (Dataset licence CC BY 4.0.)

[11] Sarker et al., BLPD / LPNR_Dataset, *PLOS ONE*, 2026. [check title, authors, volume; `docs/OCR_V5.md` says the repository has no licence file, ask the authors before publishing a model trained on it]

[12] morsetechlab, "yolov11-license-plate-detection" (Hugging Face model, file `license-plate-finetune-v1s.onnx`), AGPL-3.0. [check access date]

[13] revitotan, "helmet-threerider-vlm-instruct-dataset" (Hugging Face dataset), MIT. [check access date]

[14] "Dhaka-AI" dataset (2020), 3,953 images, 21 classes. [check authors, venue and licence; `publications/` notes say GPL-2.0 per Dataset Ninja]

## C. Libraries and tools (versions from the project's virtual environment)

[15] Ultralytics, "Ultralytics YOLO," version 8.4.187, AGPL-3.0. [check the recommended citation (YOLO authors and year)]

[16] PyTorch 2.14.1 and torchvision 0.29.1 (Apache-2.0 and BSD). [check the PyTorch paper citation]

[17] OpenCV 5.0.0.93 (Apache-2.0). [check the OpenCV citation]

[18] FastAPI 0.162.0 (MIT), Starlette 1.7.0 and Uvicorn 0.54.0 (BSD-3-Clause).

[19] NumPy 2.2.6, Matplotlib 3.10.9, Pillow 12.3.0, ONNX Runtime 1.23.2 (MIT), `lap` 0.5.13 (BSD-2-Clause; the Jonker-Volgenant solver). [check each package's recommended citation]

[20] Graphviz (`dot`), Inkscape, Google Chrome (headless), three.js and 3DTilesRendererJS 0.5.4 (Apache-2.0, `web/vendor/`), Leaflet, OpenStreetMap data (c) OpenStreetMap contributors (ODbL), llama.cpp (MIT). [check versions and citations]

## D. Methods and models named in the repository docs (title only; details not in a local file)

[21] fast-reid (FastReID toolbox), BoT R50-IBN-a model with VeRi-Wild weights; code Apache-2.0, VeRi-Wild data research-only (`docs/REID_DHAKA.md`). [check: authors, venue, year; VeRi-Wild dataset paper: authors, venue, year]

[22] CityFlowV2 (AI City Challenge) and VehicleX synthetic vehicles, used to train the team's own re-ID model (`models/README.md`, `docs/REID_DHAKA.md`). [check: CityFlow paper, AI City Challenge reports, VehicleX paper (ECCV 2020 per `docs/REID_DHAKA.md`)]

[23] ResNet-50-IBN-a ("IBN-Net"). [check]

[24] BoT-SORT and ByteTrack trackers (via Ultralytics). [check: titles, authors, venue, year]

[25] Qwen2.5-VL-3B-Instruct, Qwen3-VL-2B-Instruct, Qwen3-VL-8B-Instruct and Qwen3-VL-Plus (Alibaba). Qwen2.5-VL-3B is Apache-2.0 per `models/README.md`. [check: Qwen-VL reports, licences of Qwen3-VL, GGUF conversion by ggml-org]

[26] DINOv2 and CLIP (tested and rejected for re-ID, `docs/REID_DHAKA.md`). [check]

[27] Max-pressure signal control (Varaiya), used in `surveillance/optimize/` (`docs/OPTIMIZE.md`). [check: title, venue, year]

[28] MAGSAC++ homography estimation and ORB features (`docs/CORRIDOR.md`). [check]

[29] SSLCommerz payment gateway documentation (`docs/PAYMENTS.md`). [check]

[30] Bangladesh Road Transport Act, 2018. [Team to cite from the official gazette; no text is in the repository.]

[31] Z. Zheng, "Vehicle_reID-Collection" list on GitHub, https://github.com/layumi/Vehicle_reID-Collection, read 2026-12-11 (`docs/REID_DHAKA.md`). [check]
