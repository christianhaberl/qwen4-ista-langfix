# German answers: reading notes (2026-12-10/11)

Every German answer of both checks was read (by AI agents, one reader per build); detectors were only alarms.
Verbatim examples are as the model wrote them.

## langleak-bench, German subset (12 answers per build)
| Build | English found by reading | examples |
|---|---:|---|
| ISTA IQ3_XXS, no fix | 3 / 12 | "werdenmuch stärker gestreut", "Moreover", "Additionally", "Verbrauchsprofileallow", "Finally", "controlled Explosionen" |
| ISTA IQ3_XXS + fix (Q8_0) | 1 / 12 | "ein single Knopf" |
| Unsloth UD-Q4_K_XL + fix | 0 / 12 | – |
Non-words remain in all builds: "Koffininhaltige", "Auf-und-Babewegung" (ISTA + fix); "Gasmoleücken", "Schlafgygiene" (no fix); "Koffinjhaltige", "Kraftstoffström" (Q4 + fix).

## 29 prompts × 2 runs (58 answers per build, 52 of them German)
| Build | Chinese | English insertions | examples |
|---|---:|---:|---|
| ISTA IQ3_XXS, no fix | 7 / 58 | 17 / 52 | "keine回verbindliche", "den肇事er", "fault-Based Haftung", "Bad water heating", "Nothingableiten" |
| ISTA IQ3_XXS + fix (Q8_0) | 0 / 58 | 3 / 52 | "bei electric Heating", "Static-Tarife", "risikoawarene Zielgruppe" |
| Unsloth UD-Q4_K_XL + fix | 0 / 58 | 2 / 52 (4 incl. borderline) | "einzelhouseholdlichen Nutzen", "Flexibilität, equipment und Haushaltsstruktur" |

Knowledge is not changed by the fix: in the four Austrian-law cases the results are mostly right in every build, but
statute citations are often wrong or invented (e.g. § 1319 instead of § 1320 ABGB for a dog bite, "FAGA" for FAGG).
Grammar tasks: all builds answer "der Butter" at least once (standard German: "die Butter").
