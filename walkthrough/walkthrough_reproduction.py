"""
Separate walkthrough reproduction folder.
The assignment says to reuse Sheet 3 inputs. Since those exact inputs were not
included in the task text shared here, this script reproduces the same core
walkthrough using the stated eight-row example. Replace the lists below with
the exact Sheet 3 values if they differ.
Run: python walkthrough/walkthrough_reproduction.py
"""
study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]

def average(values):
    return sum(values) / len(values)

def dot(a, b):
    if len(a) != len(b):
        raise ValueError("Vectors must have equal lengths.")
    return sum(x * y for x, y in zip(a, b))

print("SHEET 3 WALKTHROUGH REPRODUCTION")
print("Study-hour mean:", round(average(study_hours), 4))
print("Quiz-mark mean:", round(average(quiz_marks), 4))
print("Dot product of first three paired values:",
      dot(study_hours[:3], quiz_marks[:3]))
