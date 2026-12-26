# Google Drive and external drives

## External drive

Connect the drive, choose **External drive** on the page **Read files** and go to the folder in the list. If more than one drive is connected, choose one above the list. Reading from a slow USB disk takes longer, but nothing else is different.

## Google Drive

This program does not sign in to Google. It can read any disk of the computer, though, and Google has a free program that shows the Drive as a disk. This has to be done once:

1. Install Google Drive for desktop from Google and sign in.
2. In its preferences keep **Stream files** for My Drive. The files then stay on the internet. With **Mirror files** all of them are copied to the computer.
3. If the data were shared with you, open Google Drive in the browser and add a shortcut to the folder in My Drive. Folders under "Shared with me" are not on the disk without it.

After that:

1. Choose **Google Drive** on the page **Read files**. The list begins in My Drive.
2. macOS may ask if Terminal or Python can use the files of Google Drive. Allow it.
3. Go to the folder with the `.dat` files, not the whole Drive, and press **Use this folder**. Then read the files as usual.

With more than one Google account, choose one above the list. The usual places of the Drive are searched on Mac and Windows. If the program does not find it, paste the path of the folder.

## What happens while the files are read

The list of runs needs only the names and sizes of the files. The contents of a file come from the internet when the program reads it, and Google Drive keeps a temporary copy on the computer. The first reading is therefore as slow as the internet connection.

A file can arrive late. The program checks the size of each file and reads it to the last byte before it uses it. If this fails, it waits and tries again for about 45 seconds. If the file still does not come, the reading stops and the message names the file. A run is never left out silently.

The waveform plots go back to the files, so they need the connection too. Energies, times, counts and the lifetime do not need the files after the reading. To keep a data set for work without internet, click its folder with the right button and make it available offline.
