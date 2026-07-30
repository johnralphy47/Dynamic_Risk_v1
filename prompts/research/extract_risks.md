Analyze the following SEC filing excerpts for {ticker} and extract all material risk factors.

Source Text:
{context}

Return a JSON object with this exact schema:
{{
  "summary": "<2-4 sentence overview of the company's key risk profile>",
  "key_points": [
    "<material risk 1: category — specific description>",
    "<material risk 2: category — specific description>",
    "<material risk 3: category — specific description>"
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

Risk categories to consider: Market Risk, Credit Risk, Operational Risk, Regulatory Risk,
Liquidity Risk, Competitive Risk, Macroeconomic Risk, Technology Risk.
