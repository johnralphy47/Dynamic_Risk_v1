Analyze the following SEC filing excerpts for {ticker} and answer the research query.

Research Query: {query}

Source Text:
{context}

Return a JSON object with this exact schema:
{{
  "summary": "<2-4 sentence summary directly answering the query>",
  "key_points": [
    "<specific, evidence-based point 1>",
    "<specific, evidence-based point 2>",
    "<specific, evidence-based point 3>"
  ],
  "citations": [
    {{
      "accession_number": "<SEC accession number>",
      "section": "<SEC section label e.g. Risk Factors, MD&A>",
      "excerpt": "<verbatim excerpt of up to 150 characters supporting this point>"
    }}
  ],
  "confidence": {{
    "score": <float 0.0-1.0>,
    "rationale": "<one sentence explaining the confidence level>"
  }}
}}
