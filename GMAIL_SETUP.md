# Configuration Gmail pour l'envoi d'emails

## Instructions pour configurer l'envoi d'emails Gmail

Pour que le système puisse envoyer des emails depuis votre compte Gmail (`chaymaeelhamzaoui97@gmail.com`), vous devez créer un **"App Password"** (mot de passe d'application).

### Étapes :

1. **Allez sur la page des App Passwords de Google:**
   - https://myaccount.google.com/apppasswords
   - Ou : Google Account → Sécurité → Validation en 2 étapes → Mots de passe des applications

2. **Connectez-vous avec votre compte Gmail:**
   - Email: `chochoswissat@gmail.com`

3. **Activez la validation en 2 étapes (si pas déjà fait):**
   - Vous devez avoir la validation en 2 étapes activée pour créer des App Passwords
   - Allez sur : https://myaccount.google.com/security

4. **Créez un App Password:**
   - Sélectionnez "Autre (nom personnalisé)"
   - Entrez "OCP Detection System" ou un nom similaire
   - Cliquez sur "Générer"
   - **Copiez le mot de passe de 16 caractères** (ex: `abcd efgh ijkl mnop`)

5. **Configurez le mot de passe dans l'application:**
   
   **Option 1 : Via l'interface (recommandé)**
   - Ouvrez l'application
   - Allez dans **Paramètres** → **Configuration des Alertes**
   - Entrez votre App Password dans le champ "Mot de passe d'application Gmail"
   - Cliquez sur "Enregistrer les modifications"
   
   **Option 2 : Via variable d'environnement (plus sécurisé)**
   ```bash
   # Windows PowerShell
   $env:GMAIL_APP_PASSWORD = "votre_app_password_ici"
   
   # Windows CMD
   set GMAIL_APP_PASSWORD=votre_app_password_ici
   
   # Linux/Mac
   export GMAIL_APP_PASSWORD=votre_app_password_ici
   ```

### Important :

- ⚠️ **Ne partagez jamais votre App Password**
- ⚠️ **N'utilisez PAS votre mot de passe Gmail normal**
- ✅ **Utilisez uniquement un App Password de 16 caractères**
- ✅ Le mot de passe sera utilisé uniquement pour envoyer des emails depuis votre compte

### Test :

Une fois configuré, lorsque vous cliquez sur "Enregistrer les modifications", un email de test devrait être envoyé à `chaymaeelhamzaoui97@gmail.com`.

Si vous recevez l'email, la configuration est réussie ! ✅
