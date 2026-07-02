# Executive Summary: Can We Predict Startup Success and Funding?

**The question.** Using public data on over 49,000 startups (Crunchbase), we asked two things: (1) can we predict whether a startup ends up acquired, still operating, or shut down, and (2) can we predict how much total funding a startup will eventually raise, based only on its earliest signals (seed money, first big round, sector, location)?

**What we found.**

- **Predicting the exact outcome (operating vs. acquired vs. closed) does not work well.** A model that simply always guesses "still operating" — because 91% of startups in the data are — gets it right 87% of the time, and our machine learning model could not meaningfully beat that. We are being upfront about this rather than presenting a misleading accuracy number.
- **When we simplify the question to "acquired vs. closed" (i.e., was this a relative success or not), the model works noticeably better.** It correctly separates the two roughly 71% of the time in a way that is clearly better than guessing — useful as one input among several, not a standalone verdict.
- **Predicting how much total funding a startup will raise works reasonably well**, using only early information (seed funding, first major round, sector, geography, and company age at first funding). The model explains about 65% of the variation in eventual funding — enough to give investors and founders a useful ballpark figure, not an exact number.
- The single strongest early predictor of eventual funding size is how large a company's first major funding round is, along with how old the company is when it first gets funded.

**What we recommend.**

- Do not use this to answer "will this specific startup keep operating?" — the signal is too weak to act on.
- Do use the funding-size estimate as a planning input (e.g., for benchmarking a startup's fundraising trajectory against peers), understanding it is an estimate, not a guarantee.
- Use the acquired-vs-closed comparison as one supporting signal in due diligence, alongside other qualitative information — not as a sole decision criterion.

**Caveats.** The model is less reliable for startups in rare industries or countries that are underrepresented in the data, and for extreme cases (very large funding rounds, very old companies) that fall outside the range it was trained on. Public startup databases like Crunchbase also have known gaps and reporting biases (e.g., failed startups are sometimes underreported), which likely limit how well any model — including this one — can perform.
