Analyze the following SEC filing excerpts for {ticker} and extract key financial metrics and trends.

Source Text:
{context}

Return a JSON object with this exact schema:
{{
  "summary": "<2-4 sentence summary of the company's financial position and trajectory>",
  "key_points": [
    "<metric 1: name — value — trend (e.g. Revenue: $81.5B, +51% YoY)>",
    "<metric 2: name — value — trend>",
    "<metric 3: name — value — trend>"
  ],
  "citations": [
    {{
      "accession_number": "<SEC accession number>",
      "section": "<SEC section label>",
      "excerpt": "<verbatim excerpt of up to 150 characters>"
    }}
  ],
  "confidence": {{
    "score": <float 0.0-1.0>,
    "rationale": "<one sentence explaining the confidence level>"
  }}
}}

Focus on: revenue, gross margin, operating income, net income, EPS, free cash flow,
debt levels, liquidity, and year-over-year trends.
