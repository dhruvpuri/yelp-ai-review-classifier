# Appendix: Example Prompt-Response Pairs

This appendix demonstrates the different prompting strategies implemented in the Yelp Review AI System.

## A.1 Zero-Shot Classification

### Prompt:
```
Analyze this Yelp review and classify it with a star rating (1-5 stars).

Review: "The food was absolutely amazing! Great service and wonderful atmosphere. Highly recommend!"

Respond in JSON format:
{
  "stars": <1-5>,
  "explanation": "<brief explanation>"
}
```

### Response:
```json
{
  "stars": 5,
  "explanation": "Highly positive review with praise for food quality, service, and atmosphere"
}
```

## A.2 Few-Shot Classification

### Prompt:
```
Analyze Yelp reviews and classify them with star ratings (1-5 stars).

Examples:
Review: "Terrible food, slow service, never coming back!"
Response: {"stars": 1, "explanation": "Multiple negative aspects mentioned"}

Review: "Good food but service could be better."
Response: {"stars": 3, "explanation": "Mixed review with both positive and negative elements"}

Review: "Outstanding experience! Everything was perfect."
Response: {"stars": 5, "explanation": "Extremely positive review with superlative language"}

Now analyze this review:
Review: "Decent pizza, nothing special but not bad either."

Respond in JSON format:
```

### Response:
```json
{
  "stars": 3,
  "explanation": "Neutral review indicating average quality with no strong positives or negatives"
}
```

## A.3 Chain-of-Thought Reasoning

### Prompt:
```
Analyze this Yelp review step by step, then classify it with a star rating.

Review: "The pasta was overcooked but the dessert was incredible. Service was friendly."

Step 1: Identify key aspects mentioned
Step 2: Evaluate sentiment for each aspect  
Step 3: Determine overall rating
Step 4: Provide final classification

Respond in JSON format:
{
  "reasoning": "<step-by-step analysis>",
  "stars": <1-5>,
  "explanation": "<final reasoning>"
}
```

### Response:
```json
{
  "reasoning": "Step 1: Food quality (pasta negative, dessert positive), service (positive). Step 2: Mixed food experience with one negative and one very positive, good service. Step 3: Balances to slightly above average due to incredible dessert and friendly service offsetting overcooked pasta. Step 4: 4 stars for overall positive experience despite one flaw.",
  "stars": 4,
  "explanation": "Mixed review with significant positive elements (incredible dessert, friendly service) outweighing the negative (overcooked pasta)"
}
```

## A.4 Multi-Objective Business Assistant

### Prompt:
```
As a business intelligence assistant, analyze this Yelp review and provide comprehensive insights.

Review: "Food was cold when it arrived, but the flavors were good. Staff seemed overwhelmed."

Provide:
1. Star rating (1-5)
2. Key business insights
3. Suggested response to customer

Respond in JSON format:
{
  "stars": <1-5>,
  "key_insights": ["<insight1>", "<insight2>"],
  "suggested_response": "<professional response>",
  "action_items": ["<action1>", "<action2>"]
}
```

### Response:
```json
{
  "stars": 2,
  "key_insights": [
    "Food quality is good but delivery/service timing issues",
    "Staffing levels may be insufficient during peak times",
    "Temperature control in food delivery needs improvement"
  ],
  "suggested_response": "Thank you for your feedback. We apologize that your food arrived cold - this doesn't meet our standards. We're glad you enjoyed the flavors and we're working on improving our service timing. Please give us another chance to provide you with the hot, delicious meal you deserve.",
  "action_items": [
    "Review kitchen-to-delivery timing processes",
    "Assess staffing levels during peak hours",
    "Implement food temperature monitoring system"
  ]
}
```

## A.5 Key Observations

1. **Zero-Shot**: Direct and efficient, good baseline performance
2. **Few-Shot**: Improved consistency through examples
3. **Chain-of-Thought**: Enhanced reasoning transparency and accuracy
4. **Multi-Objective**: Comprehensive business intelligence beyond classification

Each approach serves different use cases depending on accuracy requirements, response time constraints, and business needs.
