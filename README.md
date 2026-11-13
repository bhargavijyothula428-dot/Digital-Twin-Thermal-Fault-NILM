\# Digital-Twin-Driven Non-Intrusive Energy Disaggregation \& Thermal Fault Prediction



\*\*Department of Electronics \& Communication Engineering — Dadi Institute of Engineering \& Technology\*\*



\## Project Overview

A 100% software-based Digital Twin framework that monitors component-level health and junction temperature $T(t)$ of an Industrial IoT Node from a single 10 kHz aggregate power rail using:

\- \*\*10 kHz Circuit \& Fault Simulator\*\* (`data\_generator.py`)

\- \*\*Discrete Wavelet Transform (`db4`) Disaggregator \& PyTorch PINN\*\* (`train\_pinn.py`)

\- \*\*ZeroMQ Asynchronous Telemetry Bus\*\* (`stream\_publisher.py`)

\- \*\*Live Interactive Streamlit Digital Twin Dashboard\*\* (`dashboard.py`)



\## How to Run on Windows

1\. Install dependencies:

&#x20;  ```bash

&#x20;  pip install -r requirements.txt

