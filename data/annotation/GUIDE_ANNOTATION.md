# Guide d'annotation — sentiment en darija algérienne

Ce guide fixe des règles communes pour que deux personnes qui annotent le même commentaire choisissent
la même étiquette. Lire le guide en entier avant de commencer, et le relire après les 100 premiers commentaires.

## La question à se poser

> **Quelle émotion l'auteur du commentaire exprime-t-il ?**

On juge l'attitude de l'auteur, pas le sujet du commentaire. Un commentaire qui parle d'un sujet triste
avec compassion n'est pas forcément négatif.

## Les 4 étiquettes

| Étiquette | Quand l'utiliser | Exemples |
|---|---|---|
| **positif** | Satisfaction, joie, félicitations, remerciements, admiration, encouragement | « ربي يحفظك خويا، فيديو هايل » · « bravo 3lik, s7a » · « merci bzaf, ça m'a aidé » |
| **négatif** | Colère, critique, moquerie méchante, déception, insulte, plainte | « خدمة خايبة، ضيعتولنا الوقت » · « 3ib 3likom » · « nul, j'ai rien compris » |
| **neutre** | Question, information, demande, fait sans émotion claire | « وقتاش تخرج الحلقة الجاية؟ » · « chhal soumtha ? » · « je suis de Sétif » |
| **pas de la darija / inutilisable** | Texte en autre langue uniquement (anglais, arabe standard sans aucune darija...), spam, publicité, texte incompréhensible | « Subscribe to my channel » · liens seuls · suite d'emojis sans texte |

## Cas difficiles

| Situation | Règle |
|---|---|
| **Sarcasme / ironie** (« يا سلام على الخدمة 👏👏 » après une critique) | Étiqueter l'émotion **réelle** : ici, négatif |
| **Positif et négatif mélangés** | Choisir l'émotion **dominante** (souvent celle de la fin). Si vraiment équilibré : neutre |
| **Invocations religieuses seules** (« ربي يرحمو », « الله يهديك ») | Selon le contexte : souhait bienveillant → positif ; « الله يهديك » adressé avec reproche → négatif |
| **Emojis seuls avec un peu de texte** | Les emojis comptent : « 😂😂 كي العادة » peut être moqueur → lire le ton |
| **Commentaire en français ou en arabe standard avec quelques mots de darija** | Le garder et l'étiqueter normalement |
| **Hésitation après 10 secondes** | Choisir **neutre** plutôt que deviner, et continuer |

## Bonnes pratiques

- Annoter par séances de 30 à 45 minutes, puis faire une pause (la fatigue augmente les erreurs).
- Ne pas changer de règle en cours de route : si une règle doit évoluer, la noter ici avec la date.
- Pour mesurer la qualité : faire annoter **les mêmes 300 premiers commentaires** par une deuxième personne,
  puis calculer l'accord avec `python -m src.agreement <annotateur1> <annotateur2>`.
  Un kappa de Cohen supérieur à 0,6 est considéré comme un bon accord.

## Journal des modifications du guide

| Date | Modification |
|---|---|
| | Version initiale |
