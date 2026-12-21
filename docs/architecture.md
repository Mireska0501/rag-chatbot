# System Architecture

## Overview

The tutoring system has a React user interface, a Python and FastAPI backend, a PostgreSQL database, and a SymPy symbolic engine.

## Frontend

The frontend of the tutoring system is built with React, Tailwind CSS, and KaTeX for rendering mathematical notation. It presents problems, collects the student's factorization attempt, and shows Socratic hints.

## Backend

The backend is built with Python and FastAPI. It receives the student's attempt, calls the symbolic engine, looks up the misconception, and returns a diagnosis and a hint.

## Symbolic engine

The symbolic engine uses SymPy for canonicalization. It parses the student's expression, expands it, factors it, and compares the expansion with the original polynomial to classify the misconception.

## Database

The database is PostgreSQL with a JSON misconception library. Each misconception entry stores its type, explanation, and Socratic hint.

## Tutoring flow

First the student submits a factorization attempt. Then the backend canonicalizes both the attempt and the correct answer with SymPy. Then the system diagnoses the misconception from the comparison. Finally the frontend shows a Socratic question that guides the student to the correction, instead of giving the answer directly.
