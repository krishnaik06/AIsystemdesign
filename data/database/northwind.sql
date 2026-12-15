-- Northwind's company database (Section 9): the facts that live in TABLES, not documents.
--
-- The documents say what the rules are ("24 days of paid leave"). This database says who
-- and how many: who works where, who heads a department, when each office is closed.
-- The "database" route answers from it with SQL that the LLM writes (text-to-SQL).
--
-- DocuMind builds storage/northwind.db from this file the first time it is needed
-- (SQL_DATABASE in .env), then only ever opens it READ-ONLY.
-- Rebuild it after editing this file:  uv run python -m app.cli db --rebuild
--
-- The comments on each column are part of the schema the LLM reads: they tell it what the
-- values look like, so it writes WHERE clauses that match.

CREATE TABLE offices (
    id          INTEGER PRIMARY KEY,
    city        TEXT NOT NULL,     -- 'Seattle', 'London', 'Berlin', 'Bengaluru', 'Singapore'
    country     TEXT NOT NULL,     -- 'USA', 'UK', 'Germany', 'India', 'Singapore'
    opened_year INTEGER NOT NULL,
    desks       INTEGER NOT NULL   -- desks available in the office
);

CREATE TABLE departments (
    id      INTEGER PRIMARY KEY,
    name    TEXT NOT NULL,         -- 'Engineering', 'Sales', 'People', 'Finance', 'IT', 'Marketing'
    head_id INTEGER                -- employees.id of the head of the department
);

CREATE TABLE employees (
    id            INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    job_title     TEXT NOT NULL,
    department_id INTEGER NOT NULL REFERENCES departments(id),
    office_id     INTEGER NOT NULL REFERENCES offices(id),
    start_date    TEXT NOT NULL,   -- ISO date, 'YYYY-MM-DD'
    contract      TEXT NOT NULL    -- 'full-time', 'part-time' or 'contractor'
);

CREATE TABLE public_holidays (
    office_id INTEGER NOT NULL REFERENCES offices(id),
    date      TEXT NOT NULL,       -- ISO date, 'YYYY-MM-DD'
    name      TEXT NOT NULL
);

INSERT INTO offices VALUES
    (1, 'Seattle',   'USA',       2012, 180),
    (2, 'London',    'UK',        2015,  90),
    (3, 'Berlin',    'Germany',   2017,  70),
    (4, 'Bengaluru', 'India',     2019, 120),
    (5, 'Singapore', 'Singapore', 2021,  40);

INSERT INTO departments VALUES
    (1, 'Engineering', 6),
    (2, 'Sales',       11),
    (3, 'People',      16),
    (4, 'Finance',     20),
    (5, 'IT',          24),
    (6, 'Marketing',   28);

INSERT INTO employees VALUES
    -- office managers (see northwind_offices.csv)
    ( 1, 'Maria Lopez',      'Office Manager',             3, 1, '2013-03-04', 'full-time'),
    ( 2, 'James Okafor',     'Office Manager',             3, 2, '2015-09-01', 'full-time'),
    ( 3, 'Anna Schmidt',     'Office Manager',             3, 3, '2017-06-12', 'full-time'),
    ( 4, 'Priya Raman',      'Office Manager',             3, 4, '2019-02-18', 'full-time'),
    ( 5, 'Daniel Tan',       'Office Manager',             3, 5, '2021-05-03', 'full-time'),
    -- Engineering
    ( 6, 'Sofia Rossi',      'VP of Engineering',          1, 1, '2014-01-13', 'full-time'),
    ( 7, 'Arjun Mehta',      'Staff Engineer',             1, 4, '2019-04-01', 'full-time'),
    ( 8, 'Lena Hoffmann',    'Senior Engineer',            1, 3, '2018-10-15', 'full-time'),
    ( 9, 'Kavya Iyer',       'Engineer',                   1, 4, '2023-07-10', 'full-time'),
    (10, 'Tom Becker',       'Engineer',                   1, 3, '2024-02-05', 'part-time'),
    -- Sales
    (11, 'Oliver Grant',     'Head of Sales',              2, 2, '2016-03-21', 'full-time'),
    (12, 'Mei Lin Wong',     'Account Executive',          2, 5, '2022-01-10', 'full-time'),
    (13, 'Ethan Brooks',     'Account Executive',          2, 1, '2021-08-16', 'full-time'),
    (14, 'Chloe Martin',     'Sales Development Rep',      2, 2, '2025-01-06', 'full-time'),
    (15, 'Rahul Nair',       'Sales Engineer',             2, 4, '2022-11-14', 'contractor'),
    -- People (HR)
    (16, 'Grace Kim',        'Head of People',             3, 1, '2015-05-11', 'full-time'),
    (17, 'Samuel Adeyemi',   'HR Business Partner',        3, 2, '2020-09-07', 'full-time'),
    (18, 'Julia Weber',      'Recruiter',                  3, 3, '2023-03-13', 'part-time'),
    (19, 'Neha Kapoor',      'Recruiter',                  3, 4, '2024-06-03', 'full-time'),
    -- Finance
    (20, 'Robert Chen',      'CFO',                        4, 1, '2013-11-04', 'full-time'),
    (21, 'Hannah Clarke',    'Finance Manager',            4, 2, '2018-01-15', 'full-time'),
    (22, 'Vikram Rao',       'Accountant',                 4, 4, '2021-03-01', 'full-time'),
    (23, 'Lucy Evans',       'Payroll Specialist',         4, 2, '2022-08-22', 'part-time'),
    -- IT
    (24, 'Marcus Johnson',   'Head of IT',                 5, 1, '2014-07-07', 'full-time'),
    (25, 'Felix Wagner',     'IT Support Specialist',      5, 3, '2020-01-20', 'full-time'),
    (26, 'Siddharth Joshi',  'Security Engineer',          5, 4, '2021-10-11', 'full-time'),
    (27, 'Amelia Scott',     'IT Support Specialist',      5, 2, '2023-05-15', 'contractor'),
    -- Marketing
    (28, 'Isabella Garcia',  'Head of Marketing',          6, 1, '2017-02-27', 'full-time'),
    (29, 'Noah Fischer',     'Content Marketer',           6, 3, '2022-04-04', 'full-time'),
    (30, 'Ananya Das',       'Marketing Analyst',          6, 4, '2024-09-16', 'part-time'),
    (31, 'Ryan Lim',         'Events Manager',             6, 5, '2023-01-09', 'full-time');

INSERT INTO public_holidays VALUES
    (1, '2026-01-01', 'New Year''s Day'),
    (1, '2026-05-25', 'Memorial Day'),
    (1, '2026-07-03', 'Independence Day (observed)'),
    (1, '2026-11-26', 'Thanksgiving'),
    (1, '2026-12-25', 'Christmas Day'),
    (2, '2026-01-01', 'New Year''s Day'),
    (2, '2026-04-03', 'Good Friday'),
    (2, '2026-05-04', 'Early May bank holiday'),
    (2, '2026-12-25', 'Christmas Day'),
    (2, '2026-12-28', 'Boxing Day (substitute day)'),
    (3, '2026-01-01', 'Neujahr'),
    (3, '2026-03-08', 'Internationaler Frauentag'),
    (3, '2026-05-01', 'Tag der Arbeit'),
    (3, '2026-10-03', 'Tag der Deutschen Einheit'),
    (3, '2026-12-25', 'Erster Weihnachtstag'),
    (4, '2026-01-26', 'Republic Day'),
    (4, '2026-08-15', 'Independence Day'),
    (4, '2026-10-02', 'Gandhi Jayanti'),
    (4, '2026-11-08', 'Deepavali'),
    (5, '2026-01-01', 'New Year''s Day'),
    (5, '2026-02-17', 'Chinese New Year'),
    (5, '2026-08-10', 'National Day (observed)'),
    (5, '2026-12-25', 'Christmas Day');
