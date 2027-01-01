# MobileCICD-Bench main category labeling guideline

Each entry gets exactly one `main_category`. Labels follow the failure's root cause, not the stage where it surfaced. Which RAG module the system would route to plays no part in the label.

| Rule | Category | Definition |
| --- | --- | --- |
| R1 | merge_conflict | Git integration failures: merge conflicts (content, add/add, modify/delete) and push rejections caused by branch divergence (non-fast-forward). |
| R2 | signing | Code signing: provisioning profile, signing identity, certificate, keystore, export/signing step, and toolchain failures while loading the signing configuration (e.g. AGP signing config). |
| R3 | authentication | Authentication/authorization: invalid or missing credentials, tokens, permission errors. Applies even during package resolution when the root cause is authorization. |
| R4 | dependency | Package/dependency resolution (SPM, CocoaPods, Gradle): a package cannot be downloaded or resolved, missing package or local package path, missing dependency declaration. Network/DNS failures during package resolution belong here. Failures that surface at compile time after packages resolved (symbol conflicts, build plugin artifacts, kapt) belong to R6. |
| R5 | resource | Infrastructure: agent disconnects, disk, memory/daemon crashes, lock contention, timeouts, manual aborts, and network/connectivity failures outside package resolution (clone, upload connection, webhook DNS). |
| R6 | build_artifact | Code and configuration: compile, link, test, lint failures (including package-induced compile errors); pipeline/Jenkinsfile, scheme, branch and tool configuration errors; upload/distribution steps where the script cannot process the server response. |
