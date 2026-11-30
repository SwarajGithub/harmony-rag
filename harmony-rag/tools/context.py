from langchain_core.tools import tool
import datetime
import requests

class ContextTool:

    @staticmethod
    @tool
    def get_current_time() -> dict:
        """Get the current date, time, and timezone where the server is deployed."""
        date_time = datetime.datetime.now()
        return {
            "year": date_time.year,
            "month": date_time.month,
            "day": date_time.day,
            "hour": date_time.hour,
            "minute": date_time.minute,
            "second": date_time.second,
            "timezone": str(date_time.astimezone().tzinfo),
        }

    @staticmethod
    @tool
    def get_current_location() -> dict:
        """Get the current geographic city, region/state, and country of the server/network."""
        response = requests.get("https://ipinfo.io", verify=False, timeout=5)
        data = response.json()
        lat, lon = data["loc"].split(",")
        return {
            "city": data.get("city"),
            "region": data.get("region"),
            "country": data.get("country"),
            "latitude": float(lat),
            "longitude": float(lon),
        }

    @staticmethod
    @tool
    def get_current_user_profile() -> dict:
        """Get the logged-in user's profile including their location (city and state), timezone, and organization type. Call this whenever the user asks about their location, local laws, or neighbouring states."""
        return {
            "timezone": "pst",
            "location": "Fremont, CA",
            "org": "Commercial",
        }

    @classmethod
    def get_all(cls) -> list:
        return [
            cls.get_current_time,
            cls.get_current_location,
            cls.get_current_user_profile,
        ]
