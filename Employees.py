import pandas as pd
import random
from faker import Faker

fake = Faker()

# Define departments and roles
departments = {
    "Engineering": ["Software Engineer", "DevOps Engineer", "QA Engineer", "Data Engineer"],
    "Product": ["Product Manager", "Product Designer", "UX Researcher"],
    "Sales": ["Sales Executive", "Account Manager"],
    "Marketing": ["Content Strategist", "SEO Specialist", "Social Media Manager"],
    "HR": ["HR Manager", "Recruiter"],
    "Finance": ["Financial Analyst", "Accountant"],
    "IT": ["IT Support Specialist", "System Administrator"]
}

education_levels = [
    "B.Sc. in Computer Science",
    "B.A. in Business Administration",
    "M.Sc. in Data Science",
    "B.Sc. in Information Technology",
    "MBA",
    "B.A. in Marketing",
    "B.Sc. in Finance",
    "M.Sc. in Human Resources",
    "B.Sc. in Electrical Engineering",
    "M.Sc. in Computer Engineering"
]

# Generate 50 employees
employees = []
employee_id = 1

# Distribute employees across departments
department_counts = {
    "Engineering": 50,
    "Product": 30,
    "Sales": 25,
    "Marketing": 20,
    "HR": 15,
    "Finance": 20,
    "IT": 20
}

for dept, count in department_counts.items():
    roles = departments[dept]
    for _ in range(count):
        name = fake.name()
        role = random.choice(roles)
        age = random.randint(22, 55)
        education = random.choice(education_levels)
        
        # Generate email based on name
        email_name = name.lower().replace(" ", ".").replace("'", "")
        email = f"{email_name}@sap.com"
        
        employees.append({
            "Employee ID": employee_id,
            "Name": name,
            "Age": age,
            "Department": dept,
            "Role": role,
            "Education": education,
            "Email": email
        })
        employee_id += 1

# Create DataFrame and save to CSV
df = pd.DataFrame(employees)
df.to_csv("employees.csv", index=False)

print("CSV file 'employees.csv' with email addresses has been created.")

# print(employees.head())