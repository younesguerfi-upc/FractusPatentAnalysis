
import re

import requests
from bs4 import BeautifulSoup


class PatentLoader:

    BASE_URL = "https://patents.google.com/patent"

    def fetch_patent(self, patent_id, *, extended=False):

        patent_id = patent_id.strip().upper()

        if not re.fullmatch(r"US\d+[A-Z]\d?", patent_id):
            raise ValueError("Invalid US patent number.")

        url = f"{self.BASE_URL}/{patent_id}/en"

        print(f"Retrieving patent: {patent_id}")
        print(f"Source: {url}")

        response = requests.get(url, timeout=30)
        response.raise_for_status()

        print(f"HTTP status: {response.status_code}")

        soup = BeautifulSoup(response.text, "html.parser")

        title = self.get_metadata(soup, "DC.title")
        abstract = self.get_metadata(soup, "DC.description")

        if not title or not abstract:
            raise ValueError(
                "Patent title or abstract could not be extracted."
            )

        patent_data = {
            "patent_id": patent_id,
            "title": title,
            "abstract": abstract,

            "assignee": self.get_itemprop(
                soup, "assigneeOriginal"
            ),

            "inventors": self.get_all_itemprop(
                soup, "inventor"
            ),

            "priority_date": self.get_itemprop(
                soup, "priorityDate"
            ),

            "filing_date": self.get_itemprop(
                soup, "filingDate"
            ),

            "publication_date": self.get_itemprop(
                soup, "publicationDate"
            ),

            "source_url": url,
            "claims": self.extract_claims(soup)


        }

        if extended:
            if not soup.title or not soup.title.get_text(strip=True).startswith(patent_id + " "):
                raise ValueError("Unexpected publication identity")
            rows = soup.select('tr[itemprop="backwardReferencesOrig"]')
            patent_data["backward_us"] = list(dict.fromkeys(
                match[0] for row in rows
                if (match := re.match(r"US\d+[AB]\d\b", row.get_text(" ", strip=True)))
            ))
            patent_data["description"] = "\n".join(
                p.get_text(" ", strip=True) for p in soup.select("div.description-paragraph")
            )
            if not patent_data["description"]:
                description = soup.select_one('section[itemprop="description"], div.description')
                if description:
                    patent_data["description"] = description.get_text(" ", strip=True)
            leaves = [node for node in soup.select("div.claims div.claim")
                      if not node.select_one("div.claim")]
            if not leaves or len(leaves) != len(patent_data["claims"]):
                raise ValueError("Claim missing text or number")
        return patent_data

    @staticmethod
    def get_metadata(soup, name):

        tag = soup.find("meta", attrs={"name": name})

        if tag and tag.get("content"):
            return tag["content"].strip()

        return None

    @staticmethod
    def get_itemprop(soup, property_name):

        tag = soup.find(
            attrs={"itemprop": property_name}
        )

        if tag:
            value = (
                tag.get("content")
                or tag.get("datetime")
                or tag.get_text(" ", strip=True)
            )

            return value.strip() if value else None

        return None

    @staticmethod
    def get_all_itemprop(soup, property_name):

        tags = soup.find_all(
            attrs={"itemprop": property_name}
        )

        values = []

        for tag in tags:

            value = (
                tag.get("content")
                or tag.get("datetime")
                or tag.get_text(" ", strip=True)
            )

            if value and value.strip() not in values:
                values.append(value.strip())

        return values


    @staticmethod
    def extract_claims(soup):

        claim_elements = soup.select(
            "div.claims div.claim"
        )

        claims = []

        for element in claim_elements:

            claim_number = element.get("num")

            if not claim_number:
                continue

            claim_text = element.get_text(
                separator=" ",
                strip=True
            )

            if claim_text:
                claims.append({
                    "claim_number": int(claim_number),
                    "claim_text": claim_text
                })

        return claims

