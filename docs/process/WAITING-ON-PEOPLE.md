# Waiting on people

Written December 18, 2026, from `MASTER-TRACKER.md`, the open GitHub question issues and the Open Items Board (cards A31, A36, A39, A50, A56). Nothing here has been sent to anyone. Michael sends the messages.

No building waits on any of these answers. They close corrections to the records, or they let a finished piece be switched on.

## For Arturo (most important first)

| # | Question | Why it matters | From |
|---|---|---|---|
| 1 | Pumpkin Seeds: which bags did you use on December 14 for Setton Cocoa Crunch #13? Please send a photo of the label and the pounds left, including the Blue Stripes seeds. | An open shortage on Pumpkin Seeds cannot be closed without it. | Card A56 |
| 2 | Monk Fruit, Ground Flax and Dried Cranberries (lot 101726): please send a photo of each label, with the supplier and lot, and the pounds left. | These lots are not identified in Factory Ledger, so a recall could not follow them. | Card A56 |
| 3 | Are the 50 lb of Ground Flax and the 50 lb of Flax Seed the same bags? | One of the two may be recorded twice. | Card A56 |
| 4 | Rice Flour: how many pounds are left? | To check the lot that got its supplier lot number on December 17. | Card A56 |
| 5 | Please send a photo of the signed paper for Sunshine, November 16, BOL 111626. | The shipment has no signed copy on record. | Card A56 |
| 6 | Please recount coconut lot 6086. Which coconut is printed on the bag (Macaroon or Medium)? How many full bags and how many partial bags? What bag weight is printed? What lot number is printed on the bags? | The count may be 441 bags and not 455, and Factory Ledger has this lot under Macaroon, not Medium. | Card A31 |
| 7 | Please count the bulk Classic #9 granola on the floor. How many pounds in total? | Factory Ledger shows about 400 lb too much. The correction follows his number (see Michael, item 7). | Cards A31, A36 |
| 8 | Please send your answer on the pallet tag protocol, and print one test pallet tag and send a photo of it. | Open since December 10; it closes card A39. | Card A39 |
| 9 | For each ingredient and packaging item: at how many pounds (or pieces) should Factory Ledger warn that stock is low? | Michael decided on December 17 that Arturo proposes the amounts and Michael approves the list. The low-stock warning cannot be built before that. | Requirement B36 |
| 10 | What does the pouch machine print on a pouch: the packing date, a best-by date, or nothing on some pouches? | Needed to find pouches by the date printed on them in a recall. | Requirement B63 |

The 20 missing cases of Coconut Sweetened Medium stay unexplained. Arturo already said he does not know, so it is not asked again.

Three messages for Arturo are written on the board and not sent. They ask nothing: the new screens (card A57), "the November 11 oats are Yoshon" (card A12, best sent before the next regular granola Make), and what to do when the wrong lot was recorded (card A61).

## For Luz

| # | Question | Why it matters | From |
|---|---|---|---|
| 1 | When the first Factory Ledger email arrives from notices@cnscoinc.com, please tell Michael. If none came after an order shipped, please look in the spam folder and say so. | Until one real email is proven to reach her inbox, she has to check "My notices" a few times a day. | Card A50 |

Nothing else waits on Luz. Miriam has no open question.

## For Michael: decisions still open

| # | Decision | Recommendation | From |
|---|---|---|---|
| 1 | May a session merge pull request 430 (four test files), which repairs the six tests that fail on main every night before 5 AM? | Yes. Nothing is deployed, and the required tests check waits for it. | Issue 436 |
| 2 | For the customer Yoshon mark, should the three regular oats lots received before December 10 (64,150 lb) count as regular? | Yes, count them, as the Make screen already does. | Issue 433 |
| 3 | At the door, does a printed packing slip alone (no bill of lading) also count as "the papers were printed"? | Yes, when the slip was printed after the order became Ready. | Issue 429 |
| 4 | How is a delivery traced when only part of a crumb bag was used and no bag was emptied? | A trace-only link on the first day, and 50 lb taken off on the day the bag is finished. | Issue 432, requirement B64 |
| 5 | Should a case of repacked graham crumbs get the packing date as its lot? | Yes, if the cases are stamped or labelled with the packing date; otherwise keep the lot Arturo types. | Issue 448, requirement B64 |
| 6 | Who may edit staff contact details, and who is Arturo's backup? | Michael alone edits contacts; the four name buttons stay; the backup stays empty until he names someone. | Issues 439 and 402, requirement B15 |
| 7 | The correction of bulk Classic #9 to Arturo's counted number. | Approve it once Arturo has counted. A stock correction needs Michael's own yes. | Card A36 |
| 8 | Close the stored records of the 85 old orders that are fully shipped but still open? | They already read as Shipped on the screens. Closing the records is a separate step with its own yes. | Issue 399 |
| 9 | The wording of the customer emails (order confirmation, ready for pickup), and when to switch customer emails on. | Review the wording when he decides to turn them on. The switch stays off. | Issue 395, requirement B47 |
| 10 | Join the two supplier records "A1 Bakery" and "A1 Bakery Supply" on the Join suppliers page? | Yes if they are one company. Only Michael can press it. | Card A51 |
| 11 | The walnut delivery of November 23: the paper shows supplier lot HW05555, Factory Ledger has HW055555. Which is right? | Check the paper. Supplier lots are recorded exactly. | Practice recall, December 17 |
| 12 | Five order-intake requirements are deferred until the rest is live (B31, B35, B44, B46, B73). When does that end? | Leave them deferred until the pallet and staging work is released. | Tracker |
| 13 | The yes for each release group that is ready. | See `WORK-QUEUE.md` for what each group holds and what it still needs. | Work queue |
| 14 | Can Luz finish a purchase with oats marked "Not confirmed"? | No: leave it a draft until Regular or Yoshon is known. | Issue 438, requirement B16 |
| 15 | Which contact and commercial details in the public repository should be replaced? | Go through the list of places on the issue; nothing is changed until he says which. | Issue 446 |
| 16 | The wording of 23 clearer English and Spanish sentences on receipts, purchases and reviews. | Read the table on pull request 444. | Pull requests 444 and 449 |

## How this list is kept

A session that gets an answer removes the line and says so in its pull request. New questions go to GitHub as `question` issues first (`COMPLETION-MODE.md`, section 8) and are added here in the same documents-only pull request that updates the work queue.
