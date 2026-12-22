# Player photos (offline)

Photos the app shows, one file per player, named by the stable Transfermarkt player ID used everywhere in this
project: `<player_id>.webp` (160 px wide; the app also reads `.jpg`, `.jpeg` and `.png`). `attribution.csv` lists
the author, licence and source page of every photo; the app shows that credit under the photo, as the licences
require.

Photos come only from **Wikimedia Commons**, found through **Wikidata** (property P2446, "Transfermarkt player
ID"), and only when the licence is CC0, public domain, CC BY or CC BY-SA (including country versions). Fill or
refresh this folder once, with internet (needs Pillow):

    python scripts/download_player_images.py --all     # every player in the app; resumable

After that the app needs no internet. A player without a file here gets `app/assets/placeholder_player.svg`.
Delete a file (and its line in `attribution.csv`) to remove a photo.
