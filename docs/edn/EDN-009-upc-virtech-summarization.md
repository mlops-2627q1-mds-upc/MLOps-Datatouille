**Engineering Decision Notebook (EDN) - Entry**

**Milestone:** M4: API

**Activity / Topic (optional):** Hosting of the summarization component and comparison of the candidate platforms.

**Decision Participants:** All team members.

**Decision:** Run the summarization component on a UPC Virtech virtual machine, reached through an `ngrok` HTTPS tunnel, and use it as a fallback for Gemini, which performs the summarization by default.

**Rationale:** The project had no budget, so six candidate platforms were compared with respect to memory, persistence, networking and operational overhead (see the comparison table below). Virtech offered a good balance between memory and cost, since its virtual machine provides 4 GB of memory at no cost to the project. The other candidates offered at most 1 GB of memory on their free tiers, required a billing account or a credit card, or required an own Kubernetes cluster. The classifier is a lightweight MultinomialNB pipeline of 206.6 KB, whereas the summarizer, Falconsai/text_summarization, is a Transformer model that requires far more memory, and the 4 GB provided by Virtech are sufficient to run it on CPU. Gemini performs the summarization by default, and the UPC option is used only as a fallback, when Gemini fails or when a client requests it explicitly. The machine has no public address, so an ngrok tunnel is required. Virtech does not keep backups, and it erases the machine at the end of the term.

| Platform | Compute & Memory | Storage & Persistence | Networking & Access | Cost & Operational Overhead | Verdict for the project |
|---|---|---|---|---|---|
| UPC Virtech | 4 GB RAM, shared vCPU | 20 GB disk, no backups, erased at the end of the term | Ten public NAT ports, no TLS domain | Free (academic), manual setup and an ngrok tunnel for HTTPS | **Selected for the summarizer.** 4 GB of RAM fits the T5 model on CPU. |
| Render (free) | 512 MB RAM, 0.1 vCPU | Ephemeral filesystem, managed PostgreSQL | Public HTTPS domain, automatic TLS, deployment from Git | Free tier without infrastructure maintenance, but the free database expires | **Selected for the API and the database.** It fits the FastAPI service and the 206.6 KB classifier. |
| AWS (EC2 / ECS) | `t2/t3.micro`, 1 GB RAM | EBS volumes and snapshots | Full VPC, load balancer and security groups | Free tier limited to 12 months, credit card and complex setup | **Rejected.** Excessive for the scope, and 1 GB of RAM is tighter than Virtech for the T5 model. |
| GCP (Compute / Cloud Run) | `e2-micro`, 1 GB RAM, or serverless containers | Persistent disk and Cloud Storage | Public HTTPS endpoints | $300 trial credits, billing account required | **Rejected.** Requires a credit card and carries a risk of unexpected charges. |
| Azure (VMs / App Service) | `B1s`, 1 GB RAM, or F1 App Service | Managed disks | Public endpoints and virtual network | Student credits, higher portal and IAM complexity | **Rejected.** More configuration than Render and Virtech require. |
| Okteto | Kubernetes namespaces | Persistent volume claims | Ingress HTTPS routes | Requires an own Kubernetes cluster | **Rejected.** No hosted free compute without managing a cluster. |

**AI Involvement:** Select all that apply.

[ ] No AI involvement

[x] Information seeking

[ ] Alternative generation

[x] Alternative assessment

[ ] Recommendation

[ ] Solution generation

[ ] Other: ______________________

**Response to AI:** If AI was involved, select one.

[ ] Accepted

[x] Accepted with modifications

[ ] Rejected

[ ] Used as input for further analysis

[ ] Other: ______________________
