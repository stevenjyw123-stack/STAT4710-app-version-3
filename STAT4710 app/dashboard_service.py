import re
from collections import Counter
import pandas as pd


class DashboardService:
    def __init__(self, data_path="database.csv"):
        self.df = pd.read_csv(data_path).fillna("")
        self.df["_courses_list"] = self.df["courses mentioned"].apply(self._extract_courses)
        self.df["_skills_list"] = self.df.apply(self._extract_skills, axis=1)

    @staticmethod
    def _extract_courses(text: str) -> list[str]:
        if not str(text).strip():
            return []
        found = re.findall(r"\b(?:[A-Z]{2,5}\s*)?\d{4}\b", str(text).upper())
        return sorted({c.replace(" ", "") for c in found})

    @staticmethod
    def _extract_skills(row) -> list[str]:
        blob = f"{row.get('technical skills', '')} {row.get('tools and software', '')}".lower()
        skill_patterns = [
            ("Excel", r"\bexcel\b"),
            ("R", r"\br\b"),
            ("VBA", r"\bvba\b"),
            ("Python", r"\bpython\b"),
            ("SQL", r"\bsql\b"),
            ("Prophet", r"\bprophet\b"),
            ("IFRS 17", r"\bifrs\s*17\b"),
            ("Power BI", r"\bpower\s*bi\b"),
            ("SAS", r"\bsas\b"),
            ("RAG", r"\brag\b"),
            ("AI Agent", r"\bagent"),
            ("Tableau", r"\btableau\b"),
        ]
        return [label for label, pat in skill_patterns if re.search(pat, blob)]

    def _get_duration_distribution(self) -> list[dict]:
        """Bucket explicit duration mentions (weeks/months/days) and note unspecified rows."""
        buckets = Counter({
            "<= 4 Weeks (<= 1 Mo)": 0,
            "4 - 12 Weeks (1 - 3 Mo)": 0,
            "> 12 Weeks (> 3 Mo)": 0,
            "Duration Not Stated": 0,
        })
        for _, row in self.df.iterrows():
            text = f"{row.get('job description', '')} {row.get('job duties', '')}"
            weeks_vals = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*weeks?", text, re.I)]
            months_vals = [float(x) * 4.33 for x in re.findall(r"(\d+(?:\.\d+)?)\s*months?", text, re.I)]
            days_vals = [float(x) / 7.0 for x in re.findall(r"(\d+(?:\.\d+)?)\s*days?", text, re.I)]

            all_est = weeks_vals + months_vals + days_vals
            if not all_est:
                buckets["Duration Not Stated"] += 1
            else:
                w = all_est[0]
                if w <= 4:
                    buckets["<= 4 Weeks (<= 1 Mo)"] += 1
                elif w <= 12:
                    buckets["4 - 12 Weeks (1 - 3 Mo)"] += 1
                else:
                    buckets["> 12 Weeks (> 3 Mo)"] += 1

        return [{"name": k, "count": int(v)} for k, v in buckets.items()]

    def get_summary_stats(self) -> dict:
        """Metric cards summary data (2025 dataset)."""
        companies_clean = [str(c).strip() for c in self.df["company"] if str(c).strip()]
        major_series = self.df["major"].apply(
            lambda x: str(x).strip() if str(x).strip() else "Unspecified Major"
        )
        majors_breakdown = [
            {"name": name, "count": int(cnt)}
            for name, cnt in major_series.value_counts().items()
        ]

        return {
            "year": "2025",
            "total_records": int(len(self.df)),
            "total_companies": int(len(set(companies_clean))),
            "named_records": int(len(companies_clean)),
            "total_majors": int(major_series.nunique()),
            "total_courses": int(self.df["course"].replace("", pd.NA).dropna().nunique()),
            "majors_breakdown": majors_breakdown,
        }

    def get_chart_data(self) -> dict:
        """Charts data for dashboard summary tab."""
        # 1. Top 10 Companies (clean names, avoid truncation/empty)
        companies_series = self.df["company"].apply(
            lambda x: str(x).strip() if str(x).strip() else ""
        )
        top_companies = companies_series[companies_series != ""].value_counts().head(10)
        companies_data = [{"name": str(k), "count": int(v)} for k, v in top_companies.items()]

        # 2. Top 10 Technical Skills & Tools
        skill_counter = Counter()
        for skills in self.df["_skills_list"]:
            for s in skills:
                skill_counter[s] += 1
        top_tech_skills = [{"name": k, "count": int(v)} for k, v in skill_counter.most_common(10)]

        # 3. Top 10 Popular / Pre-Internship Courses mentioned in reports
        course_counter = Counter()
        for courses in self.df["_courses_list"]:
            for c in courses:
                course_counter[c] += 1
        top_courses = [{"name": k, "count": int(v)} for k, v in course_counter.most_common(10)]

        # 4. Internship Duration Distribution
        duration_data = self._get_duration_distribution()

        # 5. Majors Distribution
        major_series = self.df["major"].apply(
            lambda x: str(x).strip() if str(x).strip() else "Unspecified Major"
        )
        majors_data = [
            {"name": str(k), "count": int(v)}
            for k, v in major_series.value_counts().items()
        ]

        return {
            "top_companies": companies_data,
            "top_tech_skills": top_tech_skills,
            "top_courses": top_courses,
            "duration_distribution": duration_data,
            "top_majors": majors_data,
        }