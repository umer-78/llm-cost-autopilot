### US providers (gemini-1.5-flash, llama-3.1-8b, gpt-4o-mini, llama-3.1-70b, gpt-4o)

| Strategy | Accuracy | $ per 1,000 requests | Saving vs gpt-4o |
|---|---|---|---|
| everything to gpt-4o | 77.6% | 3.638 | - |
| learned router (confidence 0.88) | 77.9% | 0.833 | 77.1% |
| cascade: gemini-1.5-flash + llama-3.1-70b, escalate when they disagree | 77.6% | 2.337 | 35.8% |
| fixed task-to-model map | 78.5% | 2.480 | 31.8% |
| oracle (cheapest model that was right) | 88.7% | 0.440 | 87.9% |
| everything to gemini-1.5-flash | 63.8% | 0.103 | 97.2% |
| everything to llama-3.1-8b | 50.0% | 0.233 | 93.6% |
| everything to gpt-4o-mini | 71.4% | 0.226 | 93.8% |
| everything to llama-3.1-70b | 74.0% | 1.129 | 69.0% |

Router against gpt-4o on the same questions: +0.3 points (95% interval -1.0 to +1.6); traffic share gemini-1.5-flash 33.1%, llama-3.1-8b 6.6%, gpt-4o-mini 18.3%, llama-3.1-70b 20.4%, gpt-4o 21.7%.

### any provider (gemini-1.5-flash, llama-3.1-8b, gpt-4o-mini, deepseek-v3, llama-3.1-70b, gpt-4o)

| Strategy | Accuracy | $ per 1,000 requests | Saving vs gpt-4o |
|---|---|---|---|
| everything to gpt-4o | 77.6% | 3.638 | - |
| learned router (confidence 0.84) | 77.7% | 0.445 | 87.8% |
| cascade: gpt-4o-mini + deepseek-v3, escalate when they disagree | 77.6% | 1.151 | 68.4% |
| fixed task-to-model map | 79.1% | 2.230 | 38.7% |
| oracle (cheapest model that was right) | 89.9% | 0.385 | 89.4% |
| everything to gemini-1.5-flash | 63.8% | 0.103 | 97.2% |
| everything to llama-3.1-8b | 50.0% | 0.233 | 93.6% |
| everything to gpt-4o-mini | 71.4% | 0.226 | 93.8% |
| everything to deepseek-v3 | 78.6% | 0.379 | 89.6% |
| everything to llama-3.1-70b | 74.0% | 1.129 | 69.0% |

Router against gpt-4o on the same questions: +0.1 points (95% interval -1.3 to +1.6); traffic share gemini-1.5-flash 34.4%, llama-3.1-8b 10.0%, gpt-4o-mini 16.7%, deepseek-v3 22.7%, llama-3.1-70b 5.4%, gpt-4o 10.9%.
