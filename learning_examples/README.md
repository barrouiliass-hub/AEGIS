# Run the learning examples

Each script uses Python's standard library and runs independently. They use tiny illustrative inputs.
The measured application decisions and benchmark evidence live in the project reports.

```powershell
foreach ($example in Get-ChildItem learning_examples -Filter *.py) {
  .\.venv\Scripts\python.exe $example.FullName
}
```
