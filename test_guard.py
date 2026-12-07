def allergy_hits(text, allergies):
    lowered = text.lower()
    return [a for a in allergies if a in lowered]


print(allergy_hits("Fry the paneer with peanut oil", ["peanuts", "peanut"]))
print(allergy_hits("Fry the paneer with peanuts", ["peanuts"]))
print(allergy_hits("Add crushed almonds", ["nuts"]))