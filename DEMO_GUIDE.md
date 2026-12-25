# MicroFit judge walkthrough

## Before the presentation

Follow the [installation guide](DEPLOYMENT.md). Prepare the five models and the branch fixture, build the UI, start the service and load [Live demo](http://127.0.0.1:8765/#demo) on that same computer. Disconnect the network and rehearse a complete run. Plug in the laptop and stop other CPU-heavy work. Keep one server, browser and job active. A laptop’s execution speed determines how much fits in the time slot.

The core question for judges is “Can we keep fewer bytes live without changing the network’s answer?” Activation storage is the data moving between operations. Accounted storage also includes weights and explicit scratch. The budget applies to this second quantity.

## Three minutes

| Time | Action and talking point |
|---|---|
| 0:00–0:30 | Select **Live demo**, **SqueezeNet 1.1**, **Memory First**, **10 MiB**. This opens the actual installed file. Select **Inspect graph**, then select a node to explain how inputs constrain ordering. |
| 0:30–1:10 | Click **Run optimisation** once. Explain that a fresh CPU worker measures the original policy and supported alternatives, checks seeded inputs and verifies results. Each progress transition describes real work. |
| 1:10–1:50 | Read the actual activation peaks and median latencies aloud. Switch the timeline to **Accounted** to compare peaks with the budget. If time is tight use the recorded fallback below and say so. |
| 1:50–2:30 | Select a peak marker. Switch the graph between Original and Optimised and use Playback. Explain how an exclusively owned final-use buffer can change hands. The graph may keep exactly the same order. |
| 2:30–3:00 | Show numerical verification, the observed error, process RSS and latency. Select **Download report**. State that estimated fit needs a real device test. |

In the archived SqueezeNet 1.1 study, the accounted peak crossed 10 MiB from above to below. This is a useful budget example. Read the actual live result even if it differs. Lower activation storage can coincide with higher latency or RSS.

## Five minutes

| Time | Action and talking point |
|---|---|
| 0:00–0:45 | Open Workspace, select Branching demo, set **200 B** and **Simulate original order**. The separate-storage model predicts 260 B total. Explain simultaneous inputs and outputs. |
| 0:45–1:30 | Switch to **Live demo**. Select SqueezeNet 1.1, change the unit back to **MiB**, enter **10**, select Memory First, inspect a branch and start the run. |
| 1:30–2:30 | Explain the baseline, safe ownership transfer and row tiles. Only ready operations can move. On these classifiers the largest mandatory overlap already constrained scheduling alone. |
| 2:30–3:30 | Show both traces. Click the activation peak and inspect release and transfer names. Read the accounted budget verdict. Report any latency penalty. |
| 3:30–4:20 | Show the ONNX Runtime comparison for the unchanged model and download the report. Compare the separate coordinator RSS and worker RSS figures. Neither measures embedded SRAM. |
| 4:20–5:00 | In **Benchmark lab**, switch between the archived Balanced and Memory First profiles. On MobileNetV2 0.5, Balanced kept baseline in that study. Explain why retaining the baseline can be the right decision. |

## Offline fallback and recovery

- The Live demo continues to run from local files with no external calls. Reload the page from the running local server. A hosted link needs a network connection.
- If a live run exceeds the time slot, cancel it, switch to Workspace and choose a pretrained model. Point to **Recorded run**. These traces were captured previously. Benchmark lab also contains historical measurements. Never describe either as a new run.
- If an upload fails, read the error, then choose a prepared classifier. Static inspection cannot certify every kernel attribute. If no classifier is available, check the pinned files with the preparation command while online before presenting.
- Editing controls changes the comparison budget immediately. Run again before presenting the new plan. Exported reports retain the budget, profile, model hash and run source of the completed measurement.
