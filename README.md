# Packing List Autoflow

Reads photos of handwritten packing lists and enters them into the ERP, in batches, on ordinary Windows PCs.
No AI service and no paid service: everything is read on the PC.

**This is a beta.** It reads handwritten sheets in [one format](docs/packing-list-format.pdf), in blue or black pen on white paper. A notebook page with lines is read best. Paper without lines is read too, and so are printed table forms that are filled in by hand. The printed table with the columns CARTON NO, SIZE, CARTONS X PCS, TOTAL, GROSS WT and NET WT is entered like a handwritten sheet; on every other form a person compares the whole sheet once. Many sheets still need a person to answer a few questions before they are entered.

- A sheet is entered only when every check passes: carton numbers, cartons x pieces, page total, box weights, and the order in the ERP.
- A sheet that was read without a doubt is entered by itself. If a person should compare every sheet first, choose that in Settings.
- A sheet with a doubt is not entered. The program asks about each unclear line, one question at a time, with that piece of the photo; Enter means it is right. After the last answer the sheet is entered. Only when much of a sheet was not clear, the program shows the whole sheet once, and you send it.
- **Enter anyway** enters the table as it stands, with one click and without questions. Compare it with the paper first: the program does not check these values any more. What the ERP needs (order number, Sea or Air, box size, both weights) can not be left out.
- An order that is already in the ERP is left out by itself. If the sheet is another delivery of it, one click enters it as a new packing list.
- Every entered packing list can be printed from History: the page that the ERP prints.

## Install

For Windows 7 see [below](#windows-7). You need a 64-bit Windows 10 or 11 with Chrome or Edge, about 1 GB of free space and an internet connection. No administrator is needed.

1. Open the [newest version](https://github.com/weirderist/packing_list_autoflow/releases/latest) and click `Install-Packing-List-Autoflow.cmd`.
2. If the browser says the file could be harmful, choose **Keep**. The file is new and not signed, so browsers and Windows do not know it yet.
3. Double-click the file in the folder Downloads. If a blue window says "Windows protected your PC", click **More info**, then **Run anyway**.
4. Keep the black window open. It loads the program, checks it, puts the program and the Inbox folder on the desktop and starts the program. This can take some minutes.
5. Open **Settings** in the program. Fill in the ERP address, the login type, your own user name and your password, then click **Save settings**.
   To send photos from phones, fill in the address for phone photos too; you get it from the person who gave you this program.
   The password is kept on this PC only, sealed by Windows.

If the installation stops, the black window says why. Start the same file again after that; nothing is lost.

### Windows 7

You need a 64-bit Windows 7 with Service Pack 1 and about 1.5 GB of free space. The browser for the ERP is inside the package.

1. Open the [newest version](https://github.com/weirderist/packing_list_autoflow/releases/latest) and click `Packing-List-Autoflow-for-Windows-7.zip` (about 230 MB). If Chrome warns, choose **Keep**.
2. In the folder Downloads, click the file with the **right** mouse button, choose **Extract All**, then **Extract**.
3. Open the new folder and the folder in it, and double-click **Install**. If Windows asks, click **Run**.
4. Keep the black window open until the program starts, then go on with step 5 above.

If the black window asks for the update KB3063858, install it from Microsoft, restart the PC and start **Install** again.
Microsoft and Google no longer repair Windows 7 or its browsers. Use this browser for the ERP only.

## First use

**Practice mode** is on after the installation: everything is typed into the ERP, but nothing is saved. Try one batch like this and compare it with the paper.
Then choose **Off, save in the ERP** in Settings.

While the program works in the ERP, do not use the same ERP login on another PC. If the login is still open somewhere, the program signs in all the
same, and the other window is signed out.

## Photos from the Inbox

Put photos into the **Inbox** folder on the desktop while the program is open. A photo disappears from the Inbox when the program has taken it, after
a few seconds. Photos that are put there together become one batch; click **Start** to enter it. A photo that stays there has not been taken: open the
program, or check that it is a JPG or PNG photo. These photos stay on the PC, except in a problem report (below).

## Photos from phones

Open **Phones** in the program, click **Show phone code** and scan the code with the phone's camera. Photos that are sent together become one batch.
Photos are encrypted on the phone. During the beta a copy of each photo also goes to the maker of this program, to teach it to read better; the page
on the phone says so.

## Problem reports

Where the address for phone photos is filled in, the program sends a report to its maker by itself when something goes wrong, for example when a sheet needs a person or a step in
the ERP fails: the sheet with its photo, a picture of the program's own page or of the ERP page, and the program's log. Once a day it sends a small count of
finished sheets. With the button **Report** at the right edge a person sends one at any time, with a picture of the program's window and what became of the last sheets.
Reports are encrypted, and only the maker can open them. Passwords, the phone code and other programs are never in them.

## Update and remove

Click **Update** in the program. It never updates during a batch, and it goes back to the old version if the new one does not start.
To remove the program, use Windows Settings > Apps.

## Development (Windows, Python 3.14)

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m tools.run_tests
```

The package for Windows 7 has the same program with Python 3.8 and Chromium 109: `python packaging/build.py --windows-7`.

Photos, order data, logins and ERP addresses are never committed.
