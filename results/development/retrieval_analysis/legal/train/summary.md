# Search analysis: legal / train

- Old: `test0_current`, best: `test2_keywords_w1_mxbai`, questions: 4371
- Expert sentences found per question: old 90.6%, best 93.5%
- Best: found none 1.3%, found part 11.9%, found all 86.9%
- Compared with the old: better 10.4%, unchanged 82.6%, worse 7.0%

## Worst 10 items (best)
- nda-13: 83.4% (311 questions, median evidence 2 sentences)
- nda-18: 86.7% (93 questions, median evidence 1 sentences)
- nda-12: 88.5% (263 questions, median evidence 2 sentences)
- nda-10: 88.7% (161 questions, median evidence 1 sentences)
- nda-7: 93.6% (370 questions, median evidence 2 sentences)
- nda-4: 93.7% (371 questions, median evidence 2 sentences)
- nda-8: 94.0% (276 questions, median evidence 2 sentences)
- nda-5: 94.5% (358 questions, median evidence 1 sentences)
- nda-15: 94.7% (327 questions, median evidence 2 sentences)
- nda-11: 95.0% (60 questions, median evidence 1 sentences)

## By evidence size
- 1 sentence(s): 98.8% (2094 questions)
- 17+ sentence(s): 14.1% (4 questions)
- 2 sentence(s): 91.5% (1441 questions)
- 3-4 sentence(s): 86.0% (662 questions)
- 5-8 sentence(s): 79.0% (148 questions)
- 9-16 sentence(s): 56.5% (22 questions)

## By evidence layout
- 3 or more places: 77.7% (286 questions)
- one place: 97.7% (2767 questions)
- two places: 88.1% (1318 questions)

## Worst 8 sections
- (no section): 88.6% (8341 sentences)

## By position in the document
- 0-10%: 85.9% (448 sentences)
- 10-20%: 86.5% (1624 sentences)
- 20-30%: 88.8% (1797 sentences)
- 30-40%: 89.3% (1678 sentences)
- 40-50%: 91.9% (1224 sentences)
- 50-60%: 92.7% (786 sentences)
- 60-70%: 91.7% (411 sentences)
- 70-80%: 83.9% (211 sentences)
- 80-90%: 66.1% (109 sentences)
- 90-100%: 56.6% (53 sentences)

## By sentence length
- 1-5 words: 67.8% (394 sentences)
- 13-25: 84.3% (2114 sentences)
- 26-40: 92.5% (1860 sentences)
- 41+: 96.9% (3005 sentences)
- 6-12: 73.5% (968 sentences)

## Words shared by the search query and the evidence sentence
- 2-3 words: 91.5% (3743 sentences)
- 4 or more words: 97.7% (2291 sentences)
- one word: 81.0% (1323 sentences)
- zero words: 67.0% (984 sentences)

## Missed sentences: distance from the nearest returned sentence
- one sentence: 46.7%
- two sentences: 18.2%
- 3-5 sentences: 19.3%
- 6-20 sentences: 11.7%
- more than 20: 4.0%

## Stage analysis for test test2_keywords_w1_mxbai
- 1. reached the model: 84.7%
- 2. entered the candidates, then dropped by re-ranking or the sentence limit: 7.8%
- 3. not in the candidates: rank up to 100: 4.9%
- 4. not in the candidates: rank up to 200: 2.1%
- 5. not in the candidates: rank beyond 200: 0.5%
