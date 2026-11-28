# Graphy Codebase Analysis

> To regenerate: `graphify build` (requires `pip install graphify-cli`)

### File Structure Summary
- Total Files: 307
- Total Directories: 62
- File Extensions: .py: 164, .md: 24, .sh: 17, .json: 16, .mp4: 11, .html: 11, .js: 10, .css: 8, .gguf: 6, .txt: 4, .sha256ok: 4, .pt: 4, .onnx: 3, .mlmodel: 3, .jpg: 3, .bin: 3, .zip: 2, .gitkeep: 2, .svg: 1, .pth: 1, .jsonl: 1, .ipynb: 1, .gitignore: 1, .env: 1, .db-wal: 1, .db-shm: 1, .db: 1, .csv: 1

### Directory Tree
```
├── data
│   ├── evidence
│   │   ├── demo
│   │   │   ├── crop.jpg
│   │   │   └── snap.jpg
│   │   └── .gitkeep
│   ├── videos
│   │   ├── .gitkeep
│   │   └── 20261025_092449_side1_1.mp4
│   ├── zone_refs
│   │   └── cam1_v1.jpg
│   ├── autozone
│   ├── surveillance.db
│   ├── surveillance.db-shm
│   ├── surveillance.db-wal
│   └── vlm_settings.json
├── deploy
│   ├── push.sh
│   ├── README.md
│   └── setup.sh
├── docs
│   ├── fieldtest
│   │   └── AGENT_BRIEF.md
│   ├── CAPACITY.md
│   ├── COMPARISON_SHIHAB.md
│   ├── EVALUATION.md
│   ├── FIELDTEST.md
│   ├── OPTIMIZE.md
│   ├── PAYMENTS.md
│   ├── QUERY.md
│   ├── STORAGE.md
│   ├── TOPOLOGY.md
│   ├── VEHICLES.md
│   └── VLM.md
├── evaluation
│   ├── __init__.py
│   ├── assign.py
│   ├── detection.py
│   ├── events.py
│   ├── provenance.py
│   ├── report.py
│   ├── retrieval.py
│   ├── stats.py
│   └── tracking.py
├── groundtruth
│   └── 20261106_114019.mp4
├── models
│   ├── bd_vehicles_best_640.mlpackage
│   │   ├── Data
│   │   │   └── com.apple.CoreML
│   │   │       ├── weights
│   │   │       │   └── weight.bin
│   │   │       └── model.mlmodel
│   │   └── Manifest.json
│   ├── bd_vehicles_best_960.mlpackage
│   │   ├── Data
│   │   │   └── com.apple.CoreML
│   │   │       ├── weights
│   │   │       │   └── weight.bin
│   │   │       └── model.mlmodel
│   │   └── Manifest.json
│   ├── helmet_cls.mlpackage
│   │   ├── Data
│   │   │   └── com.apple.CoreML
│   │   │       ├── weights
│   │   │       │   └── weight.bin
│   │   │       └── model.mlmodel
│   │   └── Manifest.json
│   ├── reid
│   │   └── reid_resnet50_ibn_a_320_syn_exclS02.pth
│   ├── vlm
│   │   ├── mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf
│   │   ├── mmproj-Qwen3VL-2B-Instruct-F16.gguf
│   │   ├── mmproj-Qwen3VL-2B-Instruct-F16.gguf.sha256ok
│   │   ├── mmproj-Qwen3VL-8B-Instruct-F16.gguf
│   │   ├── mmproj-Qwen3VL-8B-Instruct-F16.gguf.sha256ok
│   │   ├── Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf
│   │   ├── Qwen3VL-2B-Instruct-Q4_K_M.gguf
│   │   ├── Qwen3VL-2B-Instruct-Q4_K_M.gguf.sha256ok
│   │   ├── Qwen3VL-8B-Instruct-Q4_K_M.gguf
│   │   └── Qwen3VL-8B-Instruct-Q4_K_M.gguf.sha256ok
│   ├── bd_plate_chars.pt
│   ├── bd_plate_ocr_v4_best.pt
│   ├── bd_vehicles_best_640.onnx
│   ├── bd_vehicles_best_960.onnx
│   ├── helmet_cls.pt
│   ├── plate_detector.onnx
│   └── README.md
├── research
│   └── cityflow
│       ├── cityflowv2.ipynb
│       └── README.md
├── results
│   ├── x2_tracks
│   │   ├── botsort.txt
│   │   └── bytetrack.txt
│   ├── optimize.json
│   ├── optimize_raw.json
│   ├── x1_detection.json
│   ├── x2_tracking.json
│   ├── x3_rules.json
│   ├── x4_impact.json
│   ├── x5_vlm.json
│   ├── x6_crosscamera.json
│   └── x7_grounding.json
├── surveillance
│   ├── fieldtest
│   │   ├── __init__.py
│   │   ├── background.py
│   │   ├── cache.py
│   │   ├── check.py
│   │   ├── harvest.py
│   │   ├── helmet.py
│   │   ├── indicators.py
│   │   ├── ocr_v4.py
│   │   ├── plates.py
│   │   ├── render.py
│   │   ├── report.py
│   │   ├── resources.py
│   │   ├── roadmarks.py
│   │   ├── roadrules.py
│   │   ├── rules.py
│   │   ├── stages.py
│   │   ├── turns.py
│   │   ├── video.py
│   │   └── wrongway.py
│   ├── optimize
│   │   ├── __init__.py
│   │   ├── google_traffic.py
│   │   ├── network.py
│   │   ├── routing.py
│   │   ├── signals.py
│   │   └── sim.py
│   ├── __init__.py
│   ├── anpr.py
│   ├── api_map.py
│   ├── api_optimize.py
│   ├── api_payments.py
│   ├── api_query.py
│   ├── api_storage.py
│   ├── api_vehicles.py
│   ├── auth.py
│   ├── autozone.py
│   ├── autozone_job.py
│   ├── camera_motion.py
│   ├── citation.py
│   ├── clips.py
│   ├── detector.py
│   ├── disputes.py
│   ├── embed.py
│   ├── geo.py
│   ├── google_signin.py
│   ├── impact.py
│   ├── ingest.py
│   ├── invoice.py
│   ├── link.py
│   ├── lookalike.py
│   ├── mailer.py
│   ├── passed.py
│   ├── payments.py
│   ├── pipeline.py
│   ├── query.py
│   ├── registry.py
│   ├── reid.py
│   ├── reid_backbone.py
│   ├── screening.py
│   ├── section_speed.py
│   ├── segment_index.py
│   ├── server.py
│   ├── sources.py
│   ├── speed.py
│   ├── storage_mgr.py
│   ├── store.py
│   ├── topology.py
│   ├── traffic_state.py
│   ├── vlm.py
│   ├── vlm_cascade.py
│   ├── webauth.py
│   └── worker.py
├── tests
│   ├── data
│   │   └── queries.jsonl
│   ├── test_accuracy.py
│   ├── test_anpr.py
│   ├── test_auth.py
│   ├── test_autozone.py
│   ├── test_behaviour.py
│   ├── test_bus_lane.py
│   ├── test_camera_motion.py
│   ├── test_cascade.py
│   ├── test_citation.py
│   ├── test_city.py
│   ├── test_disputes.py
│   ├── test_embed.py
│   ├── test_evaluation.py
│   ├── test_fieldtest_core.py
│   ├── test_fieldtest_helmet.py
│   ├── test_fieldtest_ocr_v4.py
│   ├── test_fieldtest_plates.py
│   ├── test_fieldtest_render.py
│   ├── test_fieldtest_roadmarks.py
│   ├── test_fieldtest_rules.py
│   ├── test_fieldtest_turns.py
│   ├── test_fieldtest_wrongway.py
│   ├── test_google_signin.py
│   ├── test_impact.py
│   ├── test_impact_integration.py
│   ├── test_invoice.py
│   ├── test_kerb_helmet.py
│   ├── test_lookalike.py
│   ├── test_mailer.py
│   ├── test_map.py
│   ├── test_optimize.py
│   ├── test_passed.py
│   ├── test_payments.py
│   ├── test_permissions.py
│   ├── test_query.py
│   ├── test_registry.py
│   ├── test_reid.py
│   ├── test_reid_async.py
│   ├── test_storage.py
│   ├── test_surveillance.py
│   ├── test_topology.py
│   ├── test_violations.py
│   ├── test_vlm.py
│   └── test_worker_hooks.py
├── tools
│   ├── bench_accuracy.py
│   ├── evaluate.py
│   ├── field_test.py
│   ├── fieldtest_stages.sh
│   ├── pod.sh
│   ├── pod_fetch.sh
│   ├── pod_job.sh
│   ├── pod_job2.sh
│   ├── pod_job_v4v6.sh
│   ├── pod_job_videos.sh
│   ├── pod_pause.sh
│   ├── pod_setup.sh
│   ├── reid_eval.py
│   ├── run_dashboard.sh
│   ├── save_to_volume.sh
│   ├── setup_vlm.sh
│   ├── signal_sim.py
│   ├── vlm_check.py
│   ├── vlm_probe.py
│   └── vlm_server.sh
├── training
│   ├── build_helmet_data.py
│   ├── build_ocr_ds.py
│   ├── calibrate_anpr.py
│   ├── eval_helmet_dhaka.py
│   ├── eval_helmet_heldout.py
│   ├── eval_ocr.py
│   ├── extract_motorbikes.py
│   ├── grid_anpr.py
│   ├── ground_truth_template.csv
│   ├── helmet_crops_meta.json
│   ├── helmet_labels.txt
│   ├── label_sheets.py
│   ├── README.md
│   ├── score_accuracy.py
│   ├── train_chars.py
│   └── train_helmet.py
├── videos
│   ├── ForLaneViolation
│   │   ├── 20261029_153515.mp4
│   │   └── 20261029_153602.mp4
│   ├── ForMulticameraTrack
│   │   ├── kakoli
│   │   │   ├── side1_1.mp4
│   │   │   └── side2_1.mp4
│   │   └── kuril
│   │       ├── TimeVideo_20261029_154346.mp4
│   │       └── TimeVideo_20261029_154348.mp4
│   ├── ForNRP
│   │   ├── 20261029_152836.mp4
│   │   ├── 20261029_153055.mp4
│   │   └── 20261029_153248.mp4
│   └── for shihab.zip
├── violations
│   ├── __init__.py
│   ├── base.py
│   ├── bus_blocking.py
│   ├── bus_lane.py
│   ├── engine.py
│   ├── erratic.py
│   ├── evidence.py
│   ├── helmet.py
│   ├── illegal_parking.py
│   ├── lane_change.py
│   ├── near_collision.py
│   ├── restricted_vehicle.py
│   ├── road_blocking.py
│   ├── speed_violation.py
│   ├── stationary.py
│   ├── wrong_side.py
│   └── zones.py
├── web
│   ├── app.css
│   ├── app.js
│   ├── charts.js
│   ├── city.css
│   ├── city.html
│   ├── city.js
│   ├── editor.js
│   ├── favicon.svg
│   ├── index.html
│   ├── login.html
│   ├── map.css
│   ├── map.html
│   ├── map.js
│   ├── notice.html
│   ├── payments.css
│   ├── payments.html
│   ├── payments.js
│   ├── portal.css
│   ├── portal.html
│   ├── portal.js
│   ├── privacy.html
│   ├── query.css
│   ├── query.html
│   ├── query.js
│   ├── storage.css
│   ├── storage.html
│   ├── storage.js
│   ├── vehicles.css
│   ├── vehicles.html
│   └── vehicles.js
├── ADMIN_PASSWORD
├── API
├── app.py
├── ARCHITECTURE_GRAPH.md
├── bd_plate_ocr_v4_best.zip
├── bd_vehicles_best.pt
├── .env
├── .gitignore
├── Graphy.md
├── PUBLICATION_READINESS.md
├── PUBLICATION_ROADMAPS.md
├── README.md
├── REPORT_RESULTS.md
├── requirements.txt
├── speed_tracker.py
├── speed_zones.json
├── start.sh
├── SUPERVISION.md
├── sync.sh
├── vehicle_tracker.py
├── violation_detection_plan.md
├── violation_tracker.py
└── violation_zones.json
```
