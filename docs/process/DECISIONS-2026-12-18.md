# Decisions by Michael, 2026-12-18

Michael was shown these as recommendations by Claude and approved them. They are his decisions.

| Issue | About | Decision |
|---|---|---|
| #419 | B65 and B69, a pallet taken out at the door | When a pallet is taken out at the door and the order goes out short, Arturo corrects the pallet entry, reprints and ships at once. The truck never waits for the office. Luz and Michael get the notice afterwards, and the part left behind becomes its own open order (card 06.2, 2026-12-03). The office's "Ship as it is" step applies only to an order known to be short before its papers are printed. |
| #417 | B54, confirming by supplier lot number | Refused for a product while another lot of that product is still unidentified. Arturo confirms with the lot code on the screen meanwhile. Lots received as "No lot on label" do not count. |
| #422 | B27, order status wording | The four screen wordings stay as built. Luz's notices change to "Ready" and "Ready short". The old filters move to the one status in a later job, as its own pull request. |
| #457 | Pallets, Ship quantity differs from the pallets | Record is refused until Arturo changes the quantity or corrects the pallets, with no office step, but only once the shipment check (database change 134) is switched on. Before that, a warning. Orders with no pallets entered are never affected. |
| #429 | Door correction with a packing slip only | A packing slip printed after the order became Ready counts as "the papers were printed", the same as a bill of lading. |
| #448 | B64, lot on repacked crumb cases | Keep today's rule for now (the lot Arturo types, otherwise the lot of the first delivery used). Whether to use the packing date waits for Arturo's answer on what is stamped on the cases. |
| #432 | B64, part of a crumb bag used | Trace-only link on the first day; 50 lb removed on the day the bag is finished. The current Pack path stays for partial bags. |
| #438 | B16, oats not yet known | The purchase stays a draft until Regular or Yoshon is known. No third mark. |
| #439 | B15, staff contacts | Only Michael edits stored contact details. The four sign-in buttons stay, Miriam keeps her office role, the backup stays empty. |
| #433 | B24, regular oats lots received before December 10 | Every oats lot recorded as Regular counts as regular, whatever its date. Batches made after the release from any of them cannot ship to a marked customer in season. |
| #436 | Night-time test fix | Pull request 430 (test files only) merged. |
| #446 | Public repository | Replace staff email addresses in test files with made-up ones. Leave everything else; the repository stays public. |
| #424 | Staging lane, a fault while saving the staging record | The Make still saves. Factory Ledger keeps a durable record of the staging work it could not save and flags it for review (answered from the principle of 2026-11-02 and the decision of 2026-12-09). |

Also decided on 2026-12-18: Claude (cloud session) may merge documents-only pull requests written by Codex or Claude Code as well as its own, and tells Michael afterwards.
