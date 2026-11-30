ECFR_PARTS = (
    (12, "1005", "Banking & Electronic Fund Transfers"),
    (12, "1026", "Consumer Credit & Truth in Lending"),
    (16, "312", "Children's Online Privacy (COPPA)"),
    (16, "314", "Safeguards for Customer Information"),
    (17, "240", "Securities & Broker-Dealer Rules"),
    (21, "50", "Clinical Trial Informed Consent"),
    (21, "101", "Food Labeling & Allergens"),
    (21, "803", "Medical Device Adverse Event Reporting"),
    (29, "541", "FLSA Overtime & Exempt Employees"),
    (29, "825", "Family and Medical Leave Act (FMLA)"),
    (29, "1904", "OSHA Workplace Injury Recordkeeping"),
    (40, "98", "EPA Greenhouse Gas Reporting"),
    (40, "262", "EPA Hazardous Waste Generators"),
    (45, "164", "HIPAA Security & Breach Notification"),
    (45, "171", "Healthcare Information Blocking"),
    (47, "64", "Telecommunications Consumer Privacy"),
)

EURLEX_DOCS = (
    ("Data Privacy", "32016R0679", "EU GDPR", ("Article 6", "Article 15", "Article 17", "Article 32", "Article 33", "Article 35", "Article 44")),
    ("AI Governance", "32024R1689", "EU AI Act", ("Article 5", "Article 6", "Article 9", "Article 10", "Article 13", "Article 50", "Article 53")),
    ("Digital Platforms", "32022R2065", "EU Digital Services Act", ("Article 14", "Article 16", "Article 26", "Article 27", "Article 34")),
    ("Digital Markets", "32022R1925", "EU Digital Markets Act", ("Article 5", "Article 6", "Article 7")),
    ("Cybersecurity", "32022R2554", "EU DORA", ("Article 6", "Article 11", "Article 17", "Article 19")),
    ("Cybersecurity", "32022L2555", "EU NIS2 Directive", ("Article 20", "Article 21", "Article 23")),
    ("Finance & Crypto", "32023R1114", "EU MiCA Crypto Regulation", ("Article 6", "Article 16", "Article 36", "Article 59")),
    ("Climate & Carbon", "32023R0956", "EU CBAM Carbon Border", ("Article 6", "Article 7", "Article 35")),
    ("Sustainability", "32022L2464", "EU CSRD Sustainability", ("Article 19a", "Article 29a")),
    ("Healthcare", "32017R0745", "EU Medical Device Reg", ("Article 10", "Article 61", "Article 83")),
    ("Consumer Safety", "32023R0988", "EU Product Safety Reg", ("Article 9", "Article 20", "Article 35")),
)

STATE_TOPICS = (
    ("Data Privacy", "data breach notification", ("California", "Texas", "New York")),
    ("Data Privacy", "consumer privacy data deletion", ("Virginia", "Colorado", "Illinois")),
    ("AI Governance", "artificial intelligence high risk", ("Colorado", "California", "Illinois")),
    ("AI Governance", "social media age verification", ("Florida", "Texas", "California")),
    ("Labor & Wage", "minimum wage overtime", ("New York", "California", "Washington")),
    ("Labor & Wage", "paid family medical leave", ("Massachusetts", "Illinois", "Colorado")),
    ("Environment", "greenhouse gas emissions", ("California", "New York", "Washington")),
    ("Healthcare", "health data privacy", ("Washington", "California", "New York")),
)

STATE_CODES = {
    "California": "US-CA",
    "Texas": "US-TX",
    "New York": "US-NY",
    "Florida": "US-FL",
    "Illinois": "US-IL",
    "Colorado": "US-CO",
    "Washington": "US-WA",
    "Massachusetts": "US-MA",
    "Virginia": "US-VA",
}
