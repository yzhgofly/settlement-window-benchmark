# Settlement window benchmark

Retrospective pilot, fixed-age cutoffs. Run python test.py with numpy and openpyxl. Source workbooks are fetched from the International Journal of Geoengineering Case Histories via URLs in test.py. No redistribution of workbooks. Figure 3 of IJGCH 6(4) article 7 and Figures 2 and 5 of 7(1) article 3. Use only measured columns during constant pressure or constant fill height. Fixed height need not imply constant effective stress.

Primary comparison: 120 days after plateau start, MAE (mm) at all later readings through window end. Sensitivities: 90 and 150 days. Last-reading anchored baselines. Ineligible fits omitted, no replacing them with hindsight. Rolling selection uses the last three one-reading-ahead errors. Kanda A/B are paired, repeated forecasts overlap. No population inference, physical failure detection or operational safety use.
