from pydantic import BaseModel, Field
from typing import List


class Analyst(BaseModel):
    affiliation:str = Field(description="The primary affiliation of the analyst")
    name: str = Field(description="The full name of the analyst")
    role: str = Field(description="The role of the analyst")
    description: str = Field(description="A brief description of the analyst focus, concerns, and motives.")

    @property
    def persona(self)->str:
        return f"Name: {self.name}\nRole: {self.role} at {self.affiliation} \nAffiliation: {self.affiliation}\nDescription: {self.description}"


class Perspectives(BaseModel):
    analysts: List[Analyst] = Field(description="A list of analysts providing perspectives with their roles and affiliations")


class SearchQuery(BaseModel):
    query: str = Field(description="The search query for the web search")
    
