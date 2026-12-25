---
title: Nigerian National Flood Prediction System
emoji: 🌊
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.51.0
app_file: app.py
pinned: false
license: mit
---

# 🌊 Nigerian National Flood Prediction System (pilot)

A flood early-warning dashboard for Nigeria, developed as a TETFAIR project. Enter a NIPOST postcode or choose a state to see rainfall, soil moisture and a 7-day flood risk indicator for that location.

## What works today

- **Live rainfall and soil moisture.** The past 7 days and the next 7 days for any location in Nigeria, from the Open-Meteo forecast API.
- **Location by postcode or state.** All 36 states and the FCT (at the state capital), plus a growing list of NIPOST postcode prefixes.
- **Rule-based risk indicator.** Low, Medium or High from daily rainfall (25 mm and 65 mm thresholds), raised one level when topsoil is saturated. These are pilot thresholds to be calibrated with NiMet and NIHSA.
- **SMS dispatch** through Africa's Talking, protected by an operator password.

## Scientific foundation and research alignment

This pilot is informed by peer-reviewed advances in AI-driven hydrology, specifically the global flood forecasting framework validated by **Nearing et al. (2024)** in *Nature*. The study demonstrates that AI models can reliably predict extreme floods in ungauged watersheds up to 5 days in advance, addressing the exact physical gauge scarcity faced across Nigeria.

| Dimension | Nearing et al. (2024) / Global AI Hydrology | Nigerian National Flood Prediction System |
|---|---|---|
| **Core challenge** | Developing countries lack dense physical streamflow gauge networks for traditional hydrological calibration. | Uses weather APIs and planned AI modeling to bypass physical river-sensor gaps across Nigerian basins. |
| **Forecast lead time** | Reliable extreme flood prediction up to 5 days ahead, matching or outperforming global physics-based nowcasts (GloFAS). | Provides a 7-day rainfall, soil moisture and flood risk outlook to give communities and responders actionable lead time. |
| **Spatial resolution** | Basin-scale global riverine forecasts across 80+ countries. | Localizes risk to state capitals and NIPOST postcode prefixes for neighborhood-level relevance. |
| **Last-mile delivery** | Primarily distributed through web dashboards, Search, Maps and smartphone notifications. | Closes the connectivity gap via Africa's Talking SMS dispatch to reach feature-phone users and low-bandwidth areas. |

**Design principles drawn from the study:**

- **Hybrid data integration.** Combining upstream meteorological and hydrological signals with localized NiMet and NIHSA calibration rather than relying on a single source.
- **Confidence-tiered alerting.** Because forecast skill varies across catchments, future ML alerts will incorporate reliability thresholds before triggering SMS broadcasts to prevent alert fatigue and manage dispatch costs.
- **Evidence-backed impact.** Prior research cited in Nearing et al. (2024) indicates that timely flood early warning systems can reduce fatalities by up to 43% and economic damages by 35 to 50%. This system focuses on the operational last mile required to realize those gains locally.

## In development

- A machine-learning flood model trained on NIHSA historical flood records, with a time-based backtest. Accuracy will be published once it has been tested.
- Real flood-zone mapping. The risk map currently shows clearly labelled demo zones.
- Alerts in Hausa, Yoruba, Igbo and Pidgin, reviewed by native speakers.

## Space secrets

| Secret | Purpose |
|---|---|
| `DISPATCH_PASSWORD` | Unlocks SMS sending. If not set, sending is switched off. |
| `AT_USERNAME` | Africa's Talking username (`sandbox` for testing). |
| `AT_API_KEY` | Africa's Talking API key. |
| `AT_SENDER_ID` | Optional approved sender ID. |

## Disclaimer

This is a research and demonstration system, not an official warning service. For official flood warnings, follow NEMA, NiMet and NIHSA.

## Technology

Streamlit, Pandas, NumPy, Plotly, Open-Meteo API, Africa's Talking.

## References

- Nearing, G., Cohen, D., Dube, V., Gauch, M., Gilon, O., Harrigan, S., Hassidim, A., Klotz, D., Kratzert, F., Metzger, A., Nevo, S., Pappenberger, F., Prudhomme, C., Shalev, G., Shenzis, S., Tekalign, T. Y., Weitzner, D., & Matias, Y. (2024). Global prediction of extreme floods in ungauged watersheds. *Nature*, 627, 559–563. https://doi.org/10.1038/s41586-024-07145-1

## Support

- +2348067558709
- greentimeinvestmentlimited@gmail.com
- www.gtil.ng

Let's create a sustainable solution together with the power of green technology.
