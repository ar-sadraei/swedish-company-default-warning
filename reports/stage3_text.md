# Stage 3: does the management report text add anything? (2026-12-18)

Plan: see the top of `src/text_experiment.py` (written before any text result was seen).

Rows with text: 50,860 filed in 2021 (831 bankruptcies) for training; all models below see exactly the same rows.

| Filing year | Companies | Bankruptcies | Figures only | Text only | Figures and text | Difference (figures and text minus figures only) |
|---|---|---|---|---|---|---|
| 2022 | 77,310 | 1,572 | 0.853 (0.844 to 0.861) | 0.781 | 0.859 | +0.006 (+0.000 to +0.011) |
| 2022, Brier skill against the 2021 rate | | | 0.074 | | 0.079 | |
| 2023 | 102,047 | 2,941 | 0.845 (0.839 to 0.852) | 0.782 | 0.856 | +0.011 (+0.007 to +0.014) |
| 2023, Brier skill against the 2021 rate | | | 0.073 | | 0.083 | |

## Words and word pairs with the strongest weights (text-only model)

Higher risk: restaurang, bygg, förbrukat, restaurangverksamhet, byggverksamhet, kontrollbalansräkning, inom bygg, renovering, sverige ab, verksamhet inom, företaget bedriver, transport, bedriver verksamhet, säte helsingborg, erhållna aktieägartillskott, verksamheten företaget, styrelsen har, helsingborg, restaurang och, är förbrukat

Lower risk: utdelning, konsultverksamhet, utdelning balanseras, konsultverksamhet inom, ingång utdelning, konsulttjänster, bedriver konsultverksamhet, utdelning utdelning, inom, har inte, consulting, värdepapper, aktier, räkning årets, consulting ab, it, reserv, rådgivning, utbildning, redovisning

