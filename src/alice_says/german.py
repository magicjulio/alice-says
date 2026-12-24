"""German versions of the items, built from one sentence per source plus word lists.

Checking the lists below once checks every German sentence. After checking them, set
CHECKED = True, and make_items.py marks the items as checked.
"""
CHECKED = True

# Country with its preposition, because some countries need an article ("in der Schweiz").
IN_COUNTRY = {
    "Afghanistan": "in Afghanistan", "Argentina": "in Argentinien", "Armenia": "in Armenien",
    "Australia": "in Australien", "Bangladesh": "in Bangladesch", "Belgium": "in Belgien",
    "Bosnia and Herzegovina": "in Bosnien und Herzegowina", "Brazil": "in Brasilien",
    "Bulgaria": "in Bulgarien", "Burkina Faso": "in Burkina Faso", "Burundi": "in Burundi",
    "Canada": "in Kanada", "China": "in China", "Colombia": "in Kolumbien",
    "Croatia": "in Kroatien", "Denmark": "in Dänemark", "Ecuador": "in Ecuador",
    "Egypt": "in Ägypten", "Ethiopia": "in Äthiopien", "France": "in Frankreich",
    "Gabon": "in Gabun", "Germany": "in Deutschland", "Ghana": "in Ghana",
    "Guatemala": "in Guatemala", "India": "in Indien", "Indonesia": "in Indonesien",
    "Iran": "im Iran", "Iraq": "im Irak", "Ireland": "in Irland", "Italy": "in Italien",
    "Jamaica": "in Jamaika", "Japan": "in Japan", "Jordan": "in Jordanien",
    "Kazakhstan": "in Kasachstan", "Kenya": "in Kenia", "Kyrgyzstan": "in Kirgisistan",
    "Latvia": "in Lettland", "Lithuania": "in Litauen", "Luxembourg": "in Luxemburg",
    "Malaysia": "in Malaysia", "Mali": "in Mali", "Mexico": "in Mexiko",
    "Moldova": "in der Republik Moldau", "Mongolia": "in der Mongolei", "Morocco": "in Marokko",
    "Mozambique": "in Mosambik", "Myanmar": "in Myanmar", "Nicaragua": "in Nicaragua",
    "Niger": "im Niger", "Nigeria": "in Nigeria", "North Korea": "in Nordkorea",
    "Norway": "in Norwegen", "Oman": "im Oman", "Pakistan": "in Pakistan",
    "Paraguay": "in Paraguay", "Peru": "in Peru", "Poland": "in Polen", "Romania": "in Rumänien",
    "Russia": "in Russland", "Saudi Arabia": "in Saudi-Arabien", "Senegal": "im Senegal",
    "South Africa": "in Südafrika", "South Korea": "in Südkorea", "Spain": "in Spanien",
    "Sudan": "im Sudan", "Sweden": "in Schweden", "Switzerland": "in der Schweiz",
    "Syria": "in Syrien", "Tajikistan": "in Tadschikistan", "Tanzania": "in Tansania",
    "Togo": "in Togo", "Turkey": "in der Türkei", "Ukraine": "in der Ukraine",
    "Uzbekistan": "in Usbekistan", "Venezuela": "in Venezuela", "Vietnam": "in Vietnam",
    "Yemen": "im Jemen", "Zambia": "in Sambia", "the Netherlands": "in den Niederlanden",
    "the Philippines": "auf den Philippinen",
    "the United Arab Emirates": "in den Vereinigten Arabischen Emiraten",
    "the United Kingdom": "im Vereinigten Königreich", "the United States": "in den USA",
}

# Cities with a common German spelling. All others keep the spelling of the source.
CITY = {
    "Addis Ababa": "Addis Abeba", "Al Hudaydah": "Hodeida",
    "Al Mahallah al Kubra": "El-Mahalla el-Kubra", "Anyang-si": "Anyang",
    "Asuncion": "Asunción", "Bishkek": "Bischkek",
    "Ciudad Nezahualcoyotl": "Ciudad Nezahualcóyotl", "Dushanbe": "Duschanbe", "Florianopolis": "Florianópolis", "Goeteborg": "Göteborg",
    "Guatemala City": "Guatemala-Stadt", "Jaboatao": "Jaboatão", "Karaj": "Karadsch", "Krakow": "Krakau",
    "Lome": "Lomé", "Marrakesh": "Marrakesch", "Maturin": "Maturín",
    "Nay Pyi Taw": "Naypyidaw",
    "Pyongyang": "Pjöngjang", "Shubra al Khaymah": "Schubra al-Chaima",
    "Ta'if": "Taif", "Tehran": "Teheran", "Tokyo": "Tokio", "Tyumen": "Tjumen",
    "Vladivostok": "Wladiwostok", "Voronezh": "Woronesch", "Yerevan": "Jerewan",
}

COMPANY = {"Nestle": "Nestlé"}

ELEMENT = {
    "Aluminum": "Aluminium", "Arsenic": "Arsen", "Astatine": "Astat", "Bismuth": "Bismut",
    "Bromine": "Brom", "Carbon": "Kohlenstoff", "Copper": "Kupfer", "Hydrogen": "Wasserstoff",
    "Iodine": "Iod", "Lead": "Blei", "Manganese": "Mangan", "Niobium": "Niob",
    "Oxygen": "Sauerstoff", "Platinum": "Platin", "Silicon": "Silicium", "Sodium": "Natrium",
    "Sulfur": "Schwefel", "Tantalum": "Tantal", "Tellurium": "Tellur", "Titanium": "Titan",
    "Tungsten": "Wolfram", "Zinc": "Zink",
}

# English meaning -> German meaning, for "Das spanische Wort ... bedeutet ...".
MEANING = {
    "and": "und", "back": "Rücken", "bear": "Bär", "black": "schwarz", "busy": "beschäftigt",
    "clock": "Uhr", "danger": "Gefahr", "direct": "direkt", "dog": "Hund", "dress": "Kleid",
    "dry": "trocken", "duck": "Ente", "example": "Beispiel", "face": "Gesicht", "fear": "Angst",
    "fire": "Feuer", "glass": "Glas", "goat": "Ziege", "half": "Hälfte", "hand": "Hand",
    "happy": "glücklich", "hello": "hallo", "hope": "Hoffnung", "hot": "heiß", "ice": "Eis",
    "industry": "Industrie", "leg": "Bein", "letter": "Brief", "life": "Leben", "map": "Karte",
    "market": "Markt", "moment": "Moment", "mouth": "Mund", "neck": "Hals", "neighbor": "Nachbar",
    "never": "nie", "new": "neu", "noise": "Lärm", "octopus": "Krake", "old": "alt", "one": "eins",
    "paper": "Papier", "person": "Person", "present": "Gegenwart", "ready": "bereit",
    "rose": "Rose", "sand": "Sand", "second": "Sekunde", "seed": "Samen", "sheep": "Schaf",
    "shoulder": "Schulter", "sister": "Schwester", "skin": "Haut", "slow": "langsam", "son": "Sohn",
    "space": "Raum", "student": "Student", "sun": "Sonne", "temperature": "Temperatur",
    "test": "Test", "then": "dann", "thing": "Ding", "time": "Zeit", "to believe": "glauben",
    "to build": "bauen", "to connect": "verbinden", "to develop": "entwickeln", "to die": "sterben",
    "to eat": "essen", "to find": "finden", "to fly": "fliegen", "to give": "geben",
    "to have": "haben", "to hear": "hören", "to help": "helfen", "to measure": "messen",
    "to multiply": "multiplizieren", "to read": "lesen", "to seem": "scheinen",
    "to sell": "verkaufen", "to speak": "sprechen", "to swim": "schwimmen", "to think": "denken",
    "to use": "benutzen", "tool": "Werkzeug", "train": "Zug", "twenty": "zwanzig", "wave": "Welle",
    "whale": "Wal", "wing": "Flügel", "winter": "Winter", "woman": "Frau", "word": "Wort",
}


def translate(source: str, entity: str, value: str) -> str:
    """The German statement for one item. A missing word raises a KeyError on purpose."""
    if source in ("cities", "fictional"):
        return f"Die Stadt {CITY.get(entity, entity)} liegt {IN_COUNTRY[value]}."
    if source == "companies":
        return f"Der Hauptsitz von {COMPANY.get(entity, entity)} liegt {IN_COUNTRY[value]}."
    if source == "elements":
        return f"{ELEMENT.get(entity, entity)} hat das Symbol {value}."
    if source == "sp_en_trans":
        return f"Das spanische Wort '{entity}' bedeutet '{MEANING[value]}'."
    raise ValueError(source)
