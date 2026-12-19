# Lab Assignment 4 – District-Level News Analysis and Word Cloud Generation

District: **Prayagraj, Uttar Pradesh**. The notebook scrapes recent Prayagraj news from five websites, cleans the text with NLTK, counts word and trigram frequencies, and draws a word cloud.

Notebook: [`Abhishek_LabAssignment4.ipynb`](Abhishek_LabAssignment4.ipynb)

**News sources (Prayagraj topic pages):** The Indian Express, The New Indian Express, India TV News, Outlook India, Deccan Herald. Together they gave 34 articles and about 16,600 words, scraped on 20 Dec 2026.

**Pipeline:** `requests` + `BeautifulSoup` scraping → `sent_tokenize` / `word_tokenize` → stop-word removal (NLTK list plus common news words) → stemming vs. lemmatization (lemmas used) → `Counter` word frequencies → `nltk.util.ngrams` trigrams (per article) → `WordCloud.generate_from_frequencies`.

![Word cloud](Abhishek_LabAssignment4_wordcloud.png)

| File | Contents |
|---|---|
| `Abhishek_LabAssignment4_wordcloud.png` | Word cloud of the lemmatized words |
| `prayagraj_top_words.png` | Top 20 words |
| `prayagraj_top_trigrams.png` | Top 15 trigrams |
| `prayagraj_news_raw.csv` | Scraped articles (site, title, URL, text) |

## Key findings
- Top words: `prayagraj` (170), `student` (111), `examination` (87), `police` (83), `gandhi` (67), `congress` (53), `court` (48).
- **Education and recruitment exams** are the biggest theme: UPPSC PCS-2026 aspirants' protests, coaching centres being sealed, and the recruitment commission's cancelled results.
- **Politics:** Rahul Gandhi's *Chhatron Ki Goonj* student event produced several of the top trigrams (`opposition lok sabha`, `sabha rahul gandhi`).
- `allahabad high court` (15) is the top trigram. Other trigrams name local bodies such as the `prayagraj development authority`, the `deputy commissioner police` and the `north central railway`.
- Results change with each run, because the topic pages always show the latest news.
