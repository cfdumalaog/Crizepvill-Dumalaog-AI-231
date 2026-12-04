# ME4 dashboard

This is a buildless, local-only HTML control room for ME4 / DU-ME 4. It
contains the two-slide presentation view, end-to-end data flows, requirement
checkboxes, report links, working capabilities, and explicitly open acceptance
gates.

Open `index.html` directly in a browser, or from the ME4 checkout run:

```powershell
Start-Process .\docs\dashboard\index.html
```

The page deliberately does not publish itself or call a remote service. Update
the evidence rows only after the corresponding test, provider check, device
check, or external side-effect check has actually run.
