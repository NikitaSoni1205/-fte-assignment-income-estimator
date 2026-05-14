from pydantic import BaseModel


class InputSchema(BaseModel):
    age: int
    workclass: str
    education: str
    years_of_education: int
    marital_status: str
    occupation: str
    ethnicity: str
    gender: str
    capital_gain: float
    capital_loss: float
    working_hours_per_week: int
    origin_country: str